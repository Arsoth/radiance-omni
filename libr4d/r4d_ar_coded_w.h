#pragma once
// The coded form under a shard table (uneven or empty shards, r4d_ar_shards.h). _coded_w_bytes is
// the slot a message of at most n_elem needs, _coded_w_ok whether one message and slot fit.
int64_t r4d_ar_twoshot_4rank_coded_w_bytes(int64_t n_elem, const int* shard_weights);
int r4d_ar_twoshot_4rank_coded_w_ok(int64_t n_elem, int64_t dtype, int64_t slot_stride16,
                                    const int* shard_weights);
void r4d_ar_twoshot_4rank_exact_coded_w(int64_t peer_scratch0, int64_t peer_scratch1, int64_t peer_scratch2,
                                        int64_t peer_flags0, int64_t peer_flags1, int64_t peer_flags2,
                                        int64_t my_scratch, int64_t my_flags, int64_t seq_ctrs,
                                        int64_t slot_stride16, int64_t inp, int64_t out, int64_t n_elem,
                                        int64_t rank, int64_t stream, int64_t nblocks, int64_t nthreads,
                                        int64_t drain, int64_t acq, int64_t pub, int64_t gate, int64_t gate_ctr,
                                        int64_t chain, const int* shard_weights);
