#ifndef FASTDLMS_METAL_BRIDGE_H
#define FASTDLMS_METAL_BRIDGE_H

#include <stddef.h>

/* Opaque handles over Metal's Objective-C object graph. Each is a
 * __bridge_retained id, released via mtl_release. */
typedef void *mtl_device_t;
typedef void *mtl_queue_t;
typedef void *mtl_buffer_t;
typedef void *mtl_library_t;
typedef void *mtl_pipeline_t;

mtl_device_t mtl_create_device(void);
mtl_queue_t mtl_create_queue(mtl_device_t device);

/* Buffers use MTLResourceStorageModeShared throughout -- Apple Silicon's
 * unified memory means "shared" is already CPU+GPU visible with no copy,
 * the same lever the project's design doc calls out as the thing
 * CPU-only competitors can't use. */
mtl_buffer_t mtl_new_buffer(mtl_device_t device, size_t length);
void *mtl_buffer_contents(mtl_buffer_t buffer);

/* Wraps an EXISTING page-aligned memory region (e.g. an mmap'd GGUF file)
 * as a GPU-visible buffer with no copy whatsoever, via
 * newBufferWithBytesNoCopy. ptr must be page-aligned (mmap bases always
 * are) and length is rounded up to a page multiple internally (safe for
 * mmap regions, which are whole pages). No deallocator is registered --
 * the caller owns the memory (munmap) and must keep it mapped for the
 * buffer's whole lifetime. Returns NULL on failure (e.g. unaligned ptr). */
mtl_buffer_t mtl_new_buffer_nocopy(mtl_device_t device, void *ptr, size_t length);

/* The device's maximum single-MTLBuffer size ([device maxBufferLength]) --
 * ~9.6GB on a 16GB M2 Pro, i.e. smaller than a 10GB quantized model file,
 * so zero-copy registration of a whole mmap must chunk (see
 * RegisterWeightRegion). */
size_t mtl_max_buffer_length(mtl_device_t device);

/* error_out, if non-NULL and an error occurs, receives a malloc'd C string
 * the caller must free with mtl_free_error. */
mtl_library_t mtl_load_library(mtl_device_t device, const void *data, size_t length, char **error_out);
mtl_pipeline_t mtl_make_pipeline(mtl_device_t device, mtl_library_t library, const char *function_name, char **error_out);

/* Binds buffers[i] at byte offset offsets[i] to buffer index i for
 * i in [0, num_buffers) -- offsets enable slicing tensors out of one big
 * zero-copy buffer (mtl_new_buffer_nocopy) instead of allocating one
 * MTLBuffer per tensor. offsets may be NULL, meaning all zeros.
 * Dispatches a 1D grid of grid_size threads in threadgroups of
 * threadgroup_size (clamped to the pipeline's max), and blocks until the
 * GPU finishes. */
void mtl_dispatch_1d(mtl_queue_t queue, mtl_pipeline_t pipeline,
                      mtl_buffer_t *buffers, size_t *offsets, int num_buffers,
                      long grid_size, long threadgroup_size);

/* Same as mtl_dispatch_1d but for a 2D grid (e.g. simple elementwise-style
 * kernels indexed by 2 dimensions). Uses dispatchThreads:, whose
 * "non-uniform threadgroup" support skips threads outside the logical grid
 * entirely -- fine when every thread's work is independent, but WRONG for
 * threadgroup-memory-cooperative kernels (see mtl_dispatch_threadgroups_2d). */
void mtl_dispatch_2d(mtl_queue_t queue, mtl_pipeline_t pipeline,
                      mtl_buffer_t *buffers, size_t *offsets, int num_buffers,
                      long grid_x, long grid_y,
                      long threadgroup_x, long threadgroup_y);

/* For kernels where every thread in a threadgroup must execute even if its
 * own output position is out of bounds -- e.g. a tiled GEMM, where each
 * thread cooperatively loads one element of a shared-memory tile that OTHER
 * threads then read during the reduction. dispatchThreads:'s non-uniform
 * threadgroup skipping would leave some tile slots never written, causing
 * uninitialized-memory reads. Uses dispatchThreadgroups:, which always
 * launches complete threadgroups; threadgroups_x/y counts (not raw thread
 * counts) so callers must round up themselves, and the kernel is
 * responsible for its own in-kernel bounds checks on both tile loads and
 * the final write. */
void mtl_dispatch_threadgroups_2d(mtl_queue_t queue, mtl_pipeline_t pipeline,
                                   mtl_buffer_t *buffers, size_t *offsets, int num_buffers,
                                   long threadgroups_x, long threadgroups_y,
                                   long threadgroup_x, long threadgroup_y);

/* A batch is one command buffer + one open compute encoder. Encode calls
 * only record commands; mtl_batch_commit ends encoding and submits WITHOUT
 * waiting (command buffers on one MTLCommandQueue execute in commit order
 * with memory coherence, so chained dispatches across batches stay
 * correct); mtl_batch_wait blocks until that batch completes. CPU reads of
 * any output buffer are only safe after the owning batch's wait; CPU
 * writes to a buffer are only safe if no in-flight batch references it.
 * Within one serial encoder, dispatch N+1 sees dispatch N's writes
 * (MTLDispatchTypeSerial). */
typedef void *mtl_batch_t;

mtl_batch_t mtl_batch_begin(mtl_queue_t queue);

void mtl_batch_encode_1d(mtl_batch_t batch, mtl_pipeline_t pipeline,
                          mtl_buffer_t *buffers, size_t *offsets, int num_buffers,
                          long grid_size, long threadgroup_size);

void mtl_batch_encode_threadgroups_2d(mtl_batch_t batch, mtl_pipeline_t pipeline,
                                       mtl_buffer_t *buffers, size_t *offsets, int num_buffers,
                                       long threadgroups_x, long threadgroups_y,
                                       long threadgroup_x, long threadgroup_y);

/* Ends encoding and commits without waiting. */
void mtl_batch_commit(mtl_batch_t batch);

/* Blocks until the committed batch completes. Call mtl_release after. */
void mtl_batch_wait(mtl_batch_t batch);

/* Current process phys_footprint (mach task_info TASK_VM_INFO) -- includes
 * GPU/IOKit memory that plain RSS misses; used by leak-regression tests. */
size_t mtl_phys_footprint(void);

void mtl_release(void *handle);
void mtl_free_error(char *err);

#endif
