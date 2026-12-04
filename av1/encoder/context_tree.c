/*
 * Copyright (c) 2016, Alliance for Open Media. All rights reserved.
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at www.aomedia.org/license/software. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at www.aomedia.org/license/patent.
 */

#include "av1/encoder/context_tree.h"

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "aom_dsp/aom_dsp_common.h"
#include "av1/encoder/encoder.h"
#include "av1/encoder/rd.h"

#if !CONFIG_REALTIME_ONLY
// BLOCK_SIZE uses ATTRIBUTE_PACKED (1 byte under __GNUC__ vs 4 bytes
// otherwise, e.g. MSVC/clang-cl where ATTRIBUTE_PACKED is empty), so
// PC_TREE->none sits at offset sizeof(void *) under __GNUC__ and offset 8
// otherwise (even on 32-bit).
static_assert(offsetof(PC_TREE, none) ==
                  (sizeof(BLOCK_SIZE) > 2 ? 8 : sizeof(void *)),
              "from_arena must fit in existing PC_TREE padding");
#endif  // !CONFIG_REALTIME_ONLY
static_assert(
    (1 << (PMC_POOL_NUM_SIZES - 1)) == MAX_SB_SQUARE / 16,
    "PMC_POOL_NUM_SIZES must cover all block sizes up to MAX_SB_SIZE");
static_assert(offsetof(PICK_MODE_CONTEXT, color_index_map) >=
                  sizeof(PICK_MODE_CONTEXT *),
              "freelist next pointer must fit before color_index_map");
static_assert(offsetof(PICK_MODE_CONTEXT, tx_type_map) >
                  offsetof(PICK_MODE_CONTEXT, color_index_map),
              "tx_type_map must remain after color_index_map");
static_assert(offsetof(PICK_MODE_CONTEXT, num_4x4_blk) ==
                  offsetof(PICK_MODE_CONTEXT, tx_type_map) +
                      sizeof(((PICK_MODE_CONTEXT *)0)->tx_type_map),
              "num_4x4_blk must immediately follow tx_type_map");
static_assert(
    offsetof(PICK_MODE_CONTEXT, skippable) -
            offsetof(PICK_MODE_CONTEXT, color_index_map) ==
        sizeof(((PICK_MODE_CONTEXT *)0)->color_index_map) +
            sizeof(((PICK_MODE_CONTEXT *)0)->coeff) +
            sizeof(((PICK_MODE_CONTEXT *)0)->qcoeff) +
            sizeof(((PICK_MODE_CONTEXT *)0)->dqcoeff) +
            sizeof(((PICK_MODE_CONTEXT *)0)->eobs) +
            sizeof(((PICK_MODE_CONTEXT *)0)->txb_entropy_ctx) +
            sizeof(((PICK_MODE_CONTEXT *)0)->tx_type_map) +
            sizeof(((PICK_MODE_CONTEXT *)0)->num_4x4_blk),
    "av1_zero_pmc_fast() preserved region must contain only pointer fields and "
    "num_4x4_blk");
static_assert(offsetof(PICK_MODE_CONTEXT, skippable) >
                  offsetof(PICK_MODE_CONTEXT, num_4x4_blk),
              "tail zeroing must not clobber num_4x4_blk");
static_assert(offsetof(PICK_MODE_CONTEXT, rd_mode_is_ready) >
                  offsetof(PICK_MODE_CONTEXT, skippable),
              "rd_mode_is_ready must fall within tail-zeroed region");

void av1_copy_tree_context(PICK_MODE_CONTEXT *dst_ctx,
                           PICK_MODE_CONTEXT *src_ctx) {
  assert(dst_ctx->num_4x4_blk == src_ctx->num_4x4_blk);
  dst_ctx->mic = src_ctx->mic;
  dst_ctx->mbmi_ext_best = src_ctx->mbmi_ext_best;

  dst_ctx->num_4x4_blk = src_ctx->num_4x4_blk;
  dst_ctx->skippable = src_ctx->skippable;
#if CONFIG_INTERNAL_STATS
  dst_ctx->best_mode_index = src_ctx->best_mode_index;
#endif  // CONFIG_INTERNAL_STATS

  av1_copy_array(dst_ctx->tx_type_map, src_ctx->tx_type_map,
                 src_ctx->num_4x4_blk);

  dst_ctx->rd_stats = src_ctx->rd_stats;
  dst_ctx->rd_mode_is_ready = src_ctx->rd_mode_is_ready;
}

void av1_setup_shared_coeff_buffer(const SequenceHeader *const seq_params,
                                   PC_TREE_SHARED_BUFFERS *shared_bufs,
                                   struct aom_internal_error_info *error) {
  const int num_planes = seq_params->monochrome ? 1 : MAX_MB_PLANE;
  const int max_sb_square_y = 1 << num_pels_log2_lookup[seq_params->sb_size];
  const int max_sb_square_uv = max_sb_square_y >> (seq_params->subsampling_x +
                                                   seq_params->subsampling_y);
  assert(shared_bufs->pmc_pool == NULL);
  AOM_CHECK_MEM_ERROR(error, shared_bufs->pmc_pool,
                      aom_calloc(1, sizeof(*shared_bufs->pmc_pool)));
  for (int i = 0; i < num_planes; i++) {
    const int max_num_pix =
        (i == AOM_PLANE_Y) ? max_sb_square_y : max_sb_square_uv;
    AOM_CHECK_MEM_ERROR(error, shared_bufs->coeff_buf[i],
                        aom_memalign(32, max_num_pix * sizeof(tran_low_t)));
    AOM_CHECK_MEM_ERROR(error, shared_bufs->qcoeff_buf[i],
                        aom_memalign(32, max_num_pix * sizeof(tran_low_t)));
    AOM_CHECK_MEM_ERROR(error, shared_bufs->dqcoeff_buf[i],
                        aom_memalign(32, max_num_pix * sizeof(tran_low_t)));
  }
}

static void free_pmc_bucket_list(PICK_MODE_CONTEXT **head, uint8_t *count) {
  PICK_MODE_CONTEXT *cur = *head;
  while (cur != NULL) {
    PICK_MODE_CONTEXT *next = av1_pmc_get_next_free(cur);
    aom_free(cur);
    cur = next;
  }
  *head = NULL;
  *count = 0;
}

#if !CONFIG_REALTIME_ONLY
void av1_pmc_pool_drain_pal(struct PmcPool *pool) {
  if (pool == NULL || !pool->has_pal_cached) return;
  for (int idx = 0; idx < PMC_POOL_NUM_SIZES; ++idx) {
    free_pmc_bucket_list(&pool->pmc_free[1][idx], &pool->count[1][idx]);
  }
  pool->has_pal_cached = 0;
}
#endif  // !CONFIG_REALTIME_ONLY

void av1_free_shared_coeff_buffer(PC_TREE_SHARED_BUFFERS *shared_bufs) {
  if (shared_bufs->pmc_pool != NULL) {
    struct PmcPool *const pool = shared_bufs->pmc_pool;
    for (int pal = 0; pal < PMC_POOL_NUM_PAL; ++pal) {
      for (int idx = 0; idx < PMC_POOL_NUM_SIZES; ++idx) {
        free_pmc_bucket_list(&pool->pmc_free[pal][idx], &pool->count[pal][idx]);
      }
    }
    aom_free(pool);
    shared_bufs->pmc_pool = NULL;
  }
  for (int i = 0; i < 3; i++) {
    aom_free(shared_bufs->coeff_buf[i]);
    aom_free(shared_bufs->qcoeff_buf[i]);
    aom_free(shared_bufs->dqcoeff_buf[i]);
    shared_bufs->coeff_buf[i] = NULL;
    shared_bufs->qcoeff_buf[i] = NULL;
    shared_bufs->dqcoeff_buf[i] = NULL;
  }
}

// Keep cold PMC allocation out of the hot free-list pop path in av1_alloc_pmc.
static AOM_NOINLINE PICK_MODE_CONTEXT *alloc_pmc_slow(
    int num_pix, int num_blk, bool use_palette,
    PC_TREE_SHARED_BUFFERS *shared_bufs) {
  // Infer plane count from shared_bufs capacity (1 for monochrome, 3
  // otherwise).
  const int num_planes =
      (shared_bufs->coeff_buf[AOM_PLANE_U] != NULL) ? MAX_MB_PLANE : 1;
  const size_t ctx_sz = (sizeof(PICK_MODE_CONTEXT) + 31) & ~(size_t)31;
  const size_t eob_sz = (num_blk * sizeof(uint16_t) + 31) & ~(size_t)31;
  const size_t txb_ctx_sz =
      (num_blk * sizeof(ENTROPY_CONTEXT) + 31) & ~(size_t)31;
  const size_t pal_sz =
      use_palette ? ((num_pix * sizeof(uint8_t) + 31) & ~(size_t)31) : 0;
  const size_t tx_type_sz = num_blk * sizeof(uint8_t);

  const size_t total_sz = ctx_sz + (size_t)num_planes * (eob_sz + txb_ctx_sz) +
                          2 * pal_sz + tx_type_sz;
  uint8_t *raw = (uint8_t *)aom_memalign(32, total_sz);
  if (!raw) return NULL;

  PICK_MODE_CONTEXT *ctx = (PICK_MODE_CONTEXT *)raw;
  memset(ctx, 0, sizeof(*ctx));
  ctx->num_4x4_blk = num_blk;

  uint8_t *ptr = raw + ctx_sz;
  for (int i = 0; i < num_planes; ++i) {
    ctx->coeff[i] = shared_bufs->coeff_buf[i];
    ctx->qcoeff[i] = shared_bufs->qcoeff_buf[i];
    ctx->dqcoeff[i] = shared_bufs->dqcoeff_buf[i];
    ctx->eobs[i] = (uint16_t *)ptr;
    ptr += eob_sz;
    ctx->txb_entropy_ctx[i] = ptr;
    ptr += txb_ctx_sz;
  }

  if (use_palette) {
    ctx->color_index_map[0] = ptr;
    ptr += pal_sz;
    ctx->color_index_map[1] = ptr;
    ptr += pal_sz;
  }

  ctx->tx_type_map = ptr;
  av1_zero_tx_type_map_fast(ctx->tx_type_map, num_blk);
  av1_invalid_rd_stats(&ctx->rd_stats);
  return ctx;
}

PICK_MODE_CONTEXT *av1_alloc_pmc(const struct AV1_COMP *const cpi,
                                 BLOCK_SIZE bsize,
                                 PC_TREE_SHARED_BUFFERS *shared_bufs) {
  assert(shared_bufs != NULL && bsize < BLOCK_SIZES_ALL);
  const AV1_COMMON *const cm = &cpi->common;
  int idx;
  bool use_palette;
  av1_pmc_bucket_params(bsize, cm->features.allow_screen_content_tools != 0,
                        &idx, &use_palette);
  const int num_blk = 1 << idx;
  const int num_pix = num_blk * 16;
  struct PmcPool *const pool = shared_bufs->pmc_pool;
  if (pool != NULL) {
    PICK_MODE_CONTEXT *const ctx =
        av1_pmc_pool_pop(pool, use_palette, idx, num_blk);
    if (ctx != NULL) return ctx;
  }
  return alloc_pmc_slow(num_pix, num_blk, use_palette, shared_bufs);
}

void av1_reset_pmc(PICK_MODE_CONTEXT *ctx) {
  av1_zero_tx_type_map_fast(ctx->tx_type_map, ctx->num_4x4_blk);
  av1_invalid_rd_stats(&ctx->rd_stats);
}

void av1_free_pmc(PICK_MODE_CONTEXT *ctx, int num_planes) {
  (void)num_planes;
  if (ctx == NULL) return;
  aom_free(ctx);
}

PC_TREE *av1_alloc_pc_tree_node(BLOCK_SIZE bsize) {
  PC_TREE *pc_tree = aom_calloc(1, sizeof(*pc_tree));
  if (pc_tree == NULL) return NULL;

  pc_tree->partitioning = PARTITION_NONE;
  pc_tree->block_size = bsize;

  return pc_tree;
}

#if !CONFIG_REALTIME_ONLY
void av1_free_pc_tree_arena(struct PcTreeArena *arena) { aom_free(arena); }
#endif

// Keep pooled PMC teardown out-of-line so av1_free_pc_tree_recursive
// avoids repeating av1_pmc_pool_push across every FREE_PMC_NODE site.
static AOM_NOINLINE void release_pmc_node(PICK_MODE_CONTEXT *ctx,
                                          PC_TREE_SHARED_BUFFERS *shared_bufs) {
  assert(ctx != NULL);
  av1_pmc_pool_push(shared_bufs, ctx);
}

#define FREE_PMC_NODE(CTX)                  \
  do {                                      \
    if ((CTX) != NULL) {                    \
      release_pmc_node((CTX), shared_bufs); \
      (CTX) = NULL;                         \
    }                                       \
  } while (0)

void av1_free_pc_tree_recursive(PC_TREE *pc_tree, int num_planes, int keep_best,
                                int keep_none,
                                PARTITION_SEARCH_TYPE partition_search_type,
                                PC_TREE_SHARED_BUFFERS *shared_bufs) {
  (void)num_planes;
  if (pc_tree == NULL) return;

  const BLOCK_SIZE bsize = pc_tree->block_size;
  if (!keep_best && !keep_none) {
    FREE_PMC_NODE(pc_tree->none);
    if (bsize != BLOCK_4X4) {
      for (int i = 0; i < 2; ++i) {
        FREE_PMC_NODE(pc_tree->horizontal[i]);
        FREE_PMC_NODE(pc_tree->vertical[i]);
      }
#if !CONFIG_REALTIME_ONLY
      // AB partitions require bsize > BLOCK_8X8 and are skipped under
      // VAR_BASED_PARTITION; 4-way partitions also require bsize > BLOCK_8X8.
      if (bsize > BLOCK_8X8 && partition_search_type != VAR_BASED_PARTITION) {
        for (int i = 0; i < 3; ++i) {
          FREE_PMC_NODE(pc_tree->horizontala[i]);
          FREE_PMC_NODE(pc_tree->horizontalb[i]);
          FREE_PMC_NODE(pc_tree->verticala[i]);
          FREE_PMC_NODE(pc_tree->verticalb[i]);
        }
        for (int i = 0; i < 4; ++i) {
          FREE_PMC_NODE(pc_tree->horizontal4[i]);
          FREE_PMC_NODE(pc_tree->vertical4[i]);
        }
      }
#if !defined(NDEBUG)
      if (bsize <= BLOCK_8X8 || partition_search_type == VAR_BASED_PARTITION) {
        for (int i = 0; i < 3; ++i) {
          assert(pc_tree->horizontala[i] == NULL);
          assert(pc_tree->horizontalb[i] == NULL);
          assert(pc_tree->verticala[i] == NULL);
          assert(pc_tree->verticalb[i] == NULL);
        }
        for (int i = 0; i < 4; ++i) {
          assert(pc_tree->horizontal4[i] == NULL);
          assert(pc_tree->vertical4[i] == NULL);
        }
      }
#endif  // !defined(NDEBUG)
#endif  // !CONFIG_REALTIME_ONLY
      for (int i = 0; i < 4; ++i) {
        if (pc_tree->split[i] != NULL) {
          av1_free_pc_tree_recursive(pc_tree->split[i], num_planes, 0, 0,
                                     partition_search_type, shared_bufs);
          pc_tree->split[i] = NULL;
        }
      }
#if !defined(NDEBUG)
    } else {
#if !CONFIG_REALTIME_ONLY
      if (!pc_tree->from_arena) {
#endif
        for (int i = 0; i < 2; ++i) {
          assert(pc_tree->horizontal[i] == NULL);
          assert(pc_tree->vertical[i] == NULL);
        }
#if !CONFIG_REALTIME_ONLY
        for (int i = 0; i < 3; ++i) {
          assert(pc_tree->horizontala[i] == NULL);
          assert(pc_tree->horizontalb[i] == NULL);
          assert(pc_tree->verticala[i] == NULL);
          assert(pc_tree->verticalb[i] == NULL);
        }
        for (int i = 0; i < 4; ++i) {
          assert(pc_tree->horizontal4[i] == NULL);
          assert(pc_tree->vertical4[i] == NULL);
        }
#endif
        for (int i = 0; i < 4; ++i) {
          assert(pc_tree->split[i] == NULL);
        }
#if !CONFIG_REALTIME_ONLY
      }
#endif
#endif  // !defined(NDEBUG)
    }
#if !CONFIG_REALTIME_ONLY
    if (!pc_tree->from_arena)
#endif
      aom_free(pc_tree);
    return;
  }

  if (bsize == BLOCK_4X4) {
    if (!keep_none &&
        (!keep_best || (pc_tree->partitioning != PARTITION_NONE))) {
      FREE_PMC_NODE(pc_tree->none);
    }
    return;
  }

  const PARTITION_TYPE partition = pc_tree->partitioning;
  if (!keep_none && (!keep_best || (partition != PARTITION_NONE)))
    FREE_PMC_NODE(pc_tree->none);

  for (int i = 0; i < 2; ++i) {
    if (!keep_best || (partition != PARTITION_HORZ))
      FREE_PMC_NODE(pc_tree->horizontal[i]);
    if (!keep_best || (partition != PARTITION_VERT))
      FREE_PMC_NODE(pc_tree->vertical[i]);
  }
#if !CONFIG_REALTIME_ONLY
  if (bsize > BLOCK_8X8) {
    if (!keep_best || (partition != PARTITION_HORZ_A)) {
      for (int i = 0; i < 3; ++i) FREE_PMC_NODE(pc_tree->horizontala[i]);
    }
    if (!keep_best || (partition != PARTITION_HORZ_B)) {
      for (int i = 0; i < 3; ++i) FREE_PMC_NODE(pc_tree->horizontalb[i]);
    }
    if (!keep_best || (partition != PARTITION_VERT_A)) {
      for (int i = 0; i < 3; ++i) FREE_PMC_NODE(pc_tree->verticala[i]);
    }
    if (!keep_best || (partition != PARTITION_VERT_B)) {
      for (int i = 0; i < 3; ++i) FREE_PMC_NODE(pc_tree->verticalb[i]);
    }
    if (!keep_best || (partition != PARTITION_HORZ_4)) {
      for (int i = 0; i < 4; ++i) FREE_PMC_NODE(pc_tree->horizontal4[i]);
    }
    if (!keep_best || (partition != PARTITION_VERT_4)) {
      for (int i = 0; i < 4; ++i) FREE_PMC_NODE(pc_tree->vertical4[i]);
    }
  }
#endif
  if (!keep_best || (partition != PARTITION_SPLIT)) {
    for (int i = 0; i < 4; ++i) {
      if (pc_tree->split[i] != NULL) {
        av1_free_pc_tree_recursive(pc_tree->split[i], num_planes, 0, 0,
                                   partition_search_type, shared_bufs);
        pc_tree->split[i] = NULL;
      }
    }
  }
}
#undef FREE_PMC_NODE

// Normal end-of-frame callers pass partition_search_type to keep
// VAR_BASED_PARTITION debug asserts; error/teardown paths pass
// SEARCH_PARTITION.
void av1_free_pc_tree_root(struct ThreadData *td, int num_planes,
                           PARTITION_SEARCH_TYPE partition_search_type) {
  assert(td != NULL);
  if (td->pc_root != NULL) {
    av1_free_pc_tree_recursive(td->pc_root, num_planes, 0, 0,
                               partition_search_type, &td->shared_coeff_buf);
    td->pc_root = NULL;
  }
}

void av1_init_pc_tree_root(const struct AV1Common *cm, struct ThreadData *td) {
  assert(cm != NULL && td != NULL);
  // Defensively free any leftover td->pc_root using SEARCH_PARTITION.
  av1_free_pc_tree_root(td, av1_num_planes(cm), SEARCH_PARTITION);
  td->pc_root = av1_alloc_pc_tree_node(cm->seq_params->sb_size);
  if (td->pc_root == NULL) {
    aom_internal_error(td->mb.e_mbd.error_info, AOM_CODEC_MEM_ERROR,
                       "Failed to allocate PC_TREE");
  }
}

int av1_setup_sms_tree(AV1_COMP *const cpi, ThreadData *td) {
  // The structure 'sms_tree' is used to store the simple motion search data for
  // partition pruning in inter frames. Hence, the memory allocations and
  // initializations related to it are avoided for allintra encoding mode.
  if (cpi->oxcf.kf_cfg.key_freq_max == 0) {
    av1_free_sms_tree(td);
    return 0;
  }

  AV1_COMMON *const cm = &cpi->common;
  const int stat_generation_stage = is_stat_generation_stage(cpi);
  const int is_sb_size_128 = cm->seq_params->sb_size == BLOCK_128X128;
  const int tree_nodes =
      av1_get_pc_tree_nodes(is_sb_size_128, stat_generation_stage);
  int sms_tree_index = 0;
  SIMPLE_MOTION_DATA_TREE *this_sms;
  int square_index = 1;
  int nodes;

  aom_free(td->sms_tree);
  td->sms_tree =
      (SIMPLE_MOTION_DATA_TREE *)aom_calloc(tree_nodes, sizeof(*td->sms_tree));
  if (!td->sms_tree) return -1;
  this_sms = &td->sms_tree[0];

  if (!stat_generation_stage) {
    const int leaf_factor = is_sb_size_128 ? 4 : 1;
    const int leaf_nodes = 256 * leaf_factor;

    // Sets up all the leaf nodes in the tree.
    for (sms_tree_index = 0; sms_tree_index < leaf_nodes; ++sms_tree_index) {
      SIMPLE_MOTION_DATA_TREE *const tree = &td->sms_tree[sms_tree_index];
      tree->block_size = square[0];
    }

    // Each node has 4 leaf nodes, fill each block_size level of the tree
    // from leafs to the root.
    for (nodes = leaf_nodes >> 2; nodes > 0; nodes >>= 2) {
      for (int i = 0; i < nodes; ++i) {
        SIMPLE_MOTION_DATA_TREE *const tree = &td->sms_tree[sms_tree_index];
        tree->block_size = square[square_index];
        for (int j = 0; j < 4; j++) tree->split[j] = this_sms++;
        ++sms_tree_index;
      }
      ++square_index;
    }
  } else {
    // Allocation for firstpass/LAP stage
    // TODO(Mufaddal): refactor square_index to use a common block_size macro
    // from firstpass.c
    SIMPLE_MOTION_DATA_TREE *const tree = &td->sms_tree[sms_tree_index];
    square_index = 2;
    tree->block_size = square[square_index];
  }

  // Set up the root node for the largest superblock size
  td->sms_root = &td->sms_tree[tree_nodes - 1];
  return 0;
}

void av1_free_sms_tree(ThreadData *td) {
  aom_free(td->sms_tree);
  td->sms_tree = NULL;
  td->sms_root = NULL;
}
