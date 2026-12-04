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

#ifndef AOM_AV1_ENCODER_CONTEXT_TREE_H_
#define AOM_AV1_ENCODER_CONTEXT_TREE_H_

#include <assert.h>
#include <limits.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "config/aom_config.h"

#include "aom_dsp/aom_dsp_common.h"
#include "aom_mem/aom_mem.h"
#include "aom_ports/bitops.h"
#include "av1/common/blockd.h"
#include "av1/encoder/block.h"
#include "av1/encoder/speed_features.h"

#ifdef __cplusplus
extern "C" {
#endif

struct AV1_PRIMARY;
struct AV1_COMP;
struct AV1Common;
struct PcTreeArena;
struct PmcPool;
struct ThreadData;

typedef struct {
  tran_low_t *coeff_buf[MAX_MB_PLANE];
  tran_low_t *qcoeff_buf[MAX_MB_PLANE];
  tran_low_t *dqcoeff_buf[MAX_MB_PLANE];
  struct PmcPool *pmc_pool;
} PC_TREE_SHARED_BUFFERS;

// Structure to hold snapshot of coding context during the mode picking process
typedef struct PICK_MODE_CONTEXT {
  MB_MODE_INFO mic;
  MB_MODE_INFO_EXT_FRAME mbmi_ext_best;
  // av1_zero_pmc_fast() clears [0, color_index_map) and [skippable,
  // sizeof(*ctx)), preserving the allocation pointers and |num_4x4_blk| in
  // [color_index_map, skippable). While pooled, the first sizeof(void *) bytes
  // of |mic| store the intrusive free-list next pointer. New per-block state
  // fields must be placed outside [color_index_map, skippable).
  uint8_t *color_index_map[2];

  tran_low_t *coeff[MAX_MB_PLANE];
  tran_low_t *qcoeff[MAX_MB_PLANE];
  tran_low_t *dqcoeff[MAX_MB_PLANE];
  uint16_t *eobs[MAX_MB_PLANE];
  uint8_t *txb_entropy_ctx[MAX_MB_PLANE];
  uint8_t *tx_type_map;

  int num_4x4_blk;
  // For current partition, only if all Y, U, and V transform blocks'
  // coefficients are quantized to 0, skippable is set to 1.
  int skippable;
#if CONFIG_INTERNAL_STATS
  THR_MODES best_mode_index;
#endif  // CONFIG_INTERNAL_STATS
  RD_STATS rd_stats;

  int rd_mode_is_ready;  // Flag to indicate whether rd pick mode decision has
                         // been made.
#if CONFIG_AV1_TEMPORAL_DENOISING
  int64_t newmv_sse;
  int64_t zeromv_sse;
  int64_t zeromv_lastref_sse;
  PREDICTION_MODE best_sse_inter_mode;
  int_mv best_sse_mv;
  MV_REFERENCE_FRAME best_reference_frame;
  MV_REFERENCE_FRAME best_zeromv_reference_frame;
  int sb_skip_denoising;
#endif
} PICK_MODE_CONTEXT;

typedef struct PC_TREE {
  PARTITION_TYPE partitioning;
#if !CONFIG_REALTIME_ONLY
  // 1 if arena-allocated; BLOCK_4X4 arena nodes leave fields past |none|
  // uninitialized/stale, so traversals must guard block_size != BLOCK_4X4.
  uint8_t from_arena;
#endif
  BLOCK_SIZE block_size;
  PICK_MODE_CONTEXT *none;
  PICK_MODE_CONTEXT *horizontal[2];
  PICK_MODE_CONTEXT *vertical[2];
#if !CONFIG_REALTIME_ONLY
  PICK_MODE_CONTEXT *horizontala[3];
  PICK_MODE_CONTEXT *horizontalb[3];
  PICK_MODE_CONTEXT *verticala[3];
  PICK_MODE_CONTEXT *verticalb[3];
  PICK_MODE_CONTEXT *horizontal4[4];
  PICK_MODE_CONTEXT *vertical4[4];
#endif
  struct PC_TREE *split[4];
  int index;
} PC_TREE;

typedef struct SIMPLE_MOTION_DATA_TREE {
  BLOCK_SIZE block_size;
  PARTITION_TYPE partitioning;
  struct SIMPLE_MOTION_DATA_TREE *split[4];

  // Simple motion search_features
  FULLPEL_MV start_mvs[REF_FRAMES];
  unsigned int sms_none_feat[2];
  unsigned int sms_rect_feat[8];
  int sms_none_valid;
  int sms_rect_valid;
} SIMPLE_MOTION_DATA_TREE;

/*!\cond */
#define MAX_PMC_POOL_BUCKET_DEPTH 16
#define PMC_POOL_NUM_PAL 2
#define PMC_POOL_NUM_SIZES (2 * MAX_SB_SIZE_LOG2 - 4 + 1)

// Bounded per-thread free-list pool of PICK_MODE_CONTEXT nodes indexed by
// [use_palette][get_msb(num_4x4_blk)] (at most 20 buckets * 16 = 320 nodes,
// ~0.9 MB retained per thread).
struct PmcPool {
  PICK_MODE_CONTEXT *pmc_free[PMC_POOL_NUM_PAL][PMC_POOL_NUM_SIZES];
  uint8_t count[PMC_POOL_NUM_PAL][PMC_POOL_NUM_SIZES];
#if !CONFIG_REALTIME_ONLY
  uint8_t has_pal_cached;
#endif
};

static inline void av1_pmc_bucket_params(BLOCK_SIZE bsize, bool allow_sc,
                                         int *idx, bool *use_pal) {
  assert((unsigned int)bsize < BLOCK_SIZES_ALL);
  const int shift = num_pels_log2_lookup[bsize] - 4;
  assert(shift >= 0 && shift < PMC_POOL_NUM_SIZES);
  *idx = shift;
  *use_pal = ((16 << shift) <= MAX_PALETTE_SQUARE) && allow_sc;
}

static inline int av1_pmc_size_idx(int num_blk) {
  assert(num_blk > 0 && (num_blk & (num_blk - 1)) == 0);
  const int idx = get_msb(num_blk);
  assert(idx >= 0 && idx < PMC_POOL_NUM_SIZES);
  return idx;
}

static inline PICK_MODE_CONTEXT *av1_pmc_get_next_free(const void *ctx) {
  PICK_MODE_CONTEXT *next;
  memcpy(&next, ctx, sizeof(next));
  return next;
}

static inline void av1_pmc_set_next_free(void *ctx, PICK_MODE_CONTEXT *next) {
  memcpy(ctx, &next, sizeof(next));
}

static AOM_FORCE_INLINE void av1_zero_tx_type_map_fast(uint8_t *p,
                                                       int num_blk) {
  assert(num_blk > 0 && (num_blk & (num_blk - 1)) == 0);
  if (num_blk <= 2) {
    p[0] = 0;
    p[num_blk - 1] = 0;
  } else if (num_blk == 4) {
    memset(p, 0, 4);
  } else if (num_blk == 8) {
    memset(p, 0, 8);
  } else if (num_blk == 16) {
    memset(p, 0, 16);
  } else {
    assert((num_blk & 15) == 0);
    memset(p, 0, (size_t)num_blk);
  }
}

static AOM_FORCE_INLINE void av1_zero_pmc_fast(PICK_MODE_CONTEXT *ctx) {
  const size_t tail_offset = offsetof(PICK_MODE_CONTEXT, skippable);
  memset(ctx, 0, offsetof(PICK_MODE_CONTEXT, color_index_map));
  memset((uint8_t *)ctx + tail_offset, 0, sizeof(*ctx) - tail_offset);
}

// Keep in sync with av1_invalid_rd_stats() in av1/encoder/rd.h.
static inline void av1_pmc_reset_reused(PICK_MODE_CONTEXT *ctx, int num_blk) {
  assert(ctx != NULL && ctx->num_4x4_blk == num_blk);
  assert(ctx->tx_type_map != NULL);
  // Clear tx_type_map before av1_zero_pmc_fast(). av1_zero_pmc_fast() preserves
  // the tx_type_map pointer, but static analyzers may not model its partial
  // memset() and treat the pointer as nulled afterwards.
  av1_zero_tx_type_map_fast(ctx->tx_type_map, num_blk);
  av1_zero_pmc_fast(ctx);
  ctx->rd_stats.rate = INT_MAX;
  ctx->rd_stats.dist = INT64_MAX;
  ctx->rd_stats.rdcost = INT64_MAX;
  ctx->rd_stats.sse = INT64_MAX;
  ctx->rd_stats.skip_txfm = 0;
  ctx->rd_stats.zero_rate = 0;
#if CONFIG_RD_DEBUG
  for (int plane = 0; plane < MAX_MB_PLANE; ++plane) {
    ctx->rd_stats.txb_coeff_cost[plane] = INT_MAX;
  }
#endif
}

static inline PICK_MODE_CONTEXT *av1_pmc_pool_pop(struct PmcPool *pool,
                                                  bool use_pal, int idx,
                                                  int num_blk) {
  assert(pool != NULL);
  assert(idx >= 0 && idx < PMC_POOL_NUM_SIZES);
  assert(num_blk == (1 << idx));
  PICK_MODE_CONTEXT *const ctx = pool->pmc_free[use_pal][idx];
  if (ctx != NULL) {
    pool->pmc_free[use_pal][idx] = av1_pmc_get_next_free(ctx);
    assert(pool->count[use_pal][idx] > 0);
    --pool->count[use_pal][idx];
    assert(ctx->num_4x4_blk == num_blk);
    av1_pmc_reset_reused(ctx, num_blk);
  }
  return ctx;
}

static inline void av1_pmc_pool_push(PC_TREE_SHARED_BUFFERS *shared_bufs,
                                     PICK_MODE_CONTEXT *ctx) {
  assert(shared_bufs != NULL);
  // Teardown frees pc_root and sb_pc_arena before
  // av1_free_shared_coeff_buffer(), so pool == NULL and foreign-coeff checks
  // are defensive fallbacks.
  struct PmcPool *const pool = shared_bufs->pmc_pool;
  if (pool == NULL ||
      ctx->coeff[AOM_PLANE_Y] != shared_bufs->coeff_buf[AOM_PLANE_Y]) {
    aom_free(ctx);
    return;
  }
  const bool use_pal = (ctx->color_index_map[0] != NULL);
  const int idx = av1_pmc_size_idx(ctx->num_4x4_blk);
  if (pool->count[use_pal][idx] >= MAX_PMC_POOL_BUCKET_DEPTH) {
    aom_free(ctx);
    return;
  }
#if !CONFIG_REALTIME_ONLY
  if (use_pal) pool->has_pal_cached = 1;
#endif
  av1_pmc_set_next_free(ctx, pool->pmc_free[use_pal][idx]);
  pool->pmc_free[use_pal][idx] = ctx;
  ++pool->count[use_pal][idx];
}

#if !CONFIG_REALTIME_ONLY
void av1_pmc_pool_drain_pal(struct PmcPool *pool);
#endif
/*!\endcond */

void av1_setup_shared_coeff_buffer(const SequenceHeader *const seq_params,
                                   PC_TREE_SHARED_BUFFERS *shared_bufs,
                                   struct aom_internal_error_info *error);
void av1_free_shared_coeff_buffer(PC_TREE_SHARED_BUFFERS *shared_bufs);

PC_TREE *av1_alloc_pc_tree_node(BLOCK_SIZE bsize);
void av1_free_pc_tree_recursive(PC_TREE *tree, int num_planes, int keep_best,
                                int keep_none,
                                PARTITION_SEARCH_TYPE partition_search_type,
                                PC_TREE_SHARED_BUFFERS *shared_bufs);
// Frees td->pc_root recursively if non-NULL and clears td->pc_root to NULL.
void av1_free_pc_tree_root(struct ThreadData *td, int num_planes,
                           PARTITION_SEARCH_TYPE partition_search_type);
// Frees any leftover td->pc_root and allocates a fresh root node for cm.
void av1_init_pc_tree_root(const struct AV1Common *cm, struct ThreadData *td);
#if !CONFIG_REALTIME_ONLY
void av1_free_pc_tree_arena(struct PcTreeArena *arena);
#endif

PICK_MODE_CONTEXT *av1_alloc_pmc(const struct AV1_COMP *const cpi,
                                 BLOCK_SIZE bsize,
                                 PC_TREE_SHARED_BUFFERS *shared_bufs);
void av1_reset_pmc(PICK_MODE_CONTEXT *ctx);
void av1_free_pmc(PICK_MODE_CONTEXT *ctx, int num_planes);
void av1_copy_tree_context(PICK_MODE_CONTEXT *dst_ctx,
                           PICK_MODE_CONTEXT *src_ctx);

static const BLOCK_SIZE square[MAX_SB_SIZE_LOG2 - 1] = {
  BLOCK_4X4, BLOCK_8X8, BLOCK_16X16, BLOCK_32X32, BLOCK_64X64, BLOCK_128X128,
};

static inline int av1_get_pc_tree_nodes(const int is_sb_size_128,
                                        int stat_generation_stage) {
  const int tree_nodes_inc = is_sb_size_128 ? 1024 : 0;
  const int tree_nodes =
      stat_generation_stage ? 1 : (tree_nodes_inc + 256 + 64 + 16 + 4 + 1);
  return tree_nodes;
}

// Returns 0 on success, -1 on memory allocation failure.
int av1_setup_sms_tree(struct AV1_COMP *const cpi, struct ThreadData *td);
void av1_free_sms_tree(struct ThreadData *td);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // AOM_AV1_ENCODER_CONTEXT_TREE_H_
