#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <string.h>
#include <unistd.h>
#include <mach/mach.h>
#include "bridge.h"

mtl_device_t mtl_create_device(void) {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    return (__bridge_retained void *)device;
}

mtl_queue_t mtl_create_queue(mtl_device_t device_h) {
    id<MTLDevice> device = (__bridge id<MTLDevice>)device_h;
    id<MTLCommandQueue> queue = [device newCommandQueue];
    return (__bridge_retained void *)queue;
}

mtl_buffer_t mtl_new_buffer(mtl_device_t device_h, size_t length) {
    id<MTLDevice> device = (__bridge id<MTLDevice>)device_h;
    id<MTLBuffer> buf = [device newBufferWithLength:length options:MTLResourceStorageModeShared];
    return (__bridge_retained void *)buf;
}

mtl_buffer_t mtl_new_buffer_nocopy(mtl_device_t device_h, void *ptr, size_t length) {
    id<MTLDevice> device = (__bridge id<MTLDevice>)device_h;
    size_t page = (size_t)getpagesize();
    if (((uintptr_t)ptr % page) != 0) {
        return NULL; /* newBufferWithBytesNoCopy requires page alignment */
    }
    /* Round length up to a page multiple -- required by Metal, and safe
     * for mmap regions since mappings are whole pages (bytes past EOF up
     * to the page boundary read as zero). */
    size_t rounded = (length + page - 1) / page * page;
    id<MTLBuffer> buf = [device newBufferWithBytesNoCopy:ptr
                                                  length:rounded
                                                 options:MTLResourceStorageModeShared
                                             deallocator:nil];
    return (__bridge_retained void *)buf;
}

size_t mtl_max_buffer_length(mtl_device_t device_h) {
    id<MTLDevice> device = (__bridge id<MTLDevice>)device_h;
    return (size_t)[device maxBufferLength];
}

void *mtl_buffer_contents(mtl_buffer_t buffer_h) {
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffer_h;
    return [buf contents];
}

static char *dup_error(NSError *error, const char *fallback) {
    const char *msg = error ? [[error localizedDescription] UTF8String] : fallback;
    return strdup(msg);
}

mtl_library_t mtl_load_library(mtl_device_t device_h, const void *data, size_t length, char **error_out) {
    id<MTLDevice> device = (__bridge id<MTLDevice>)device_h;
    dispatch_data_t ddata = dispatch_data_create(data, length, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    NSError *error = nil;
    id<MTLLibrary> lib = [device newLibraryWithData:ddata error:&error];
    if (lib == nil) {
        if (error_out != NULL) {
            *error_out = dup_error(error, "newLibraryWithData failed");
        }
        return NULL;
    }
    return (__bridge_retained void *)lib;
}

mtl_pipeline_t mtl_make_pipeline(mtl_device_t device_h, mtl_library_t library_h, const char *function_name, char **error_out) {
    id<MTLDevice> device = (__bridge id<MTLDevice>)device_h;
    id<MTLLibrary> lib = (__bridge id<MTLLibrary>)library_h;
    NSString *fname = [NSString stringWithUTF8String:function_name];
    id<MTLFunction> fn = [lib newFunctionWithName:fname];
    if (fn == nil) {
        if (error_out != NULL) {
            *error_out = strdup("function not found in library");
        }
        return NULL;
    }
    NSError *error = nil;
    id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
    if (pipeline == nil) {
        if (error_out != NULL) {
            *error_out = dup_error(error, "newComputePipelineStateWithFunction failed");
        }
        return NULL;
    }
    return (__bridge_retained void *)pipeline;
}

static void bind_buffers(id<MTLComputeCommandEncoder> encoder,
                         mtl_buffer_t *buffers, size_t *offsets, int num_buffers) {
    for (int i = 0; i < num_buffers; i++) {
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buffers[i];
        NSUInteger off = offsets != NULL ? (NSUInteger)offsets[i] : 0;
        [encoder setBuffer:buf offset:off atIndex:i];
    }
}

void mtl_dispatch_1d(mtl_queue_t queue_h, mtl_pipeline_t pipeline_h,
                      mtl_buffer_t *buffers, size_t *offsets, int num_buffers,
                      long grid_size, long threadgroup_size) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)queue_h;
        id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipeline_h;

        id<MTLCommandBuffer> cmdBuf = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [cmdBuf computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        bind_buffers(encoder, buffers, offsets, num_buffers);

        if (threadgroup_size > (long)pipeline.maxTotalThreadsPerThreadgroup) {
            threadgroup_size = (long)pipeline.maxTotalThreadsPerThreadgroup;
        }
        if (threadgroup_size < 1) {
            threadgroup_size = 1;
        }
        MTLSize gridSize = MTLSizeMake((NSUInteger)grid_size, 1, 1);
        MTLSize tgSize = MTLSizeMake((NSUInteger)threadgroup_size, 1, 1);
        [encoder dispatchThreads:gridSize threadsPerThreadgroup:tgSize];
        [encoder endEncoding];
        [cmdBuf commit];
        [cmdBuf waitUntilCompleted];
    }
}

void mtl_dispatch_2d(mtl_queue_t queue_h, mtl_pipeline_t pipeline_h,
                      mtl_buffer_t *buffers, size_t *offsets, int num_buffers,
                      long grid_x, long grid_y,
                      long threadgroup_x, long threadgroup_y) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)queue_h;
        id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipeline_h;

        id<MTLCommandBuffer> cmdBuf = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [cmdBuf computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        bind_buffers(encoder, buffers, offsets, num_buffers);

        MTLSize gridSize = MTLSizeMake((NSUInteger)grid_x, (NSUInteger)grid_y, 1);
        MTLSize tgSize = MTLSizeMake((NSUInteger)threadgroup_x, (NSUInteger)threadgroup_y, 1);
        [encoder dispatchThreads:gridSize threadsPerThreadgroup:tgSize];
        [encoder endEncoding];
        [cmdBuf commit];
        [cmdBuf waitUntilCompleted];
    }
}

void mtl_dispatch_threadgroups_2d(mtl_queue_t queue_h, mtl_pipeline_t pipeline_h,
                                   mtl_buffer_t *buffers, size_t *offsets, int num_buffers,
                                   long threadgroups_x, long threadgroups_y,
                                   long threadgroup_x, long threadgroup_y) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)queue_h;
        id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipeline_h;

        id<MTLCommandBuffer> cmdBuf = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [cmdBuf computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        bind_buffers(encoder, buffers, offsets, num_buffers);

        MTLSize numThreadgroups = MTLSizeMake((NSUInteger)threadgroups_x, (NSUInteger)threadgroups_y, 1);
        MTLSize tgSize = MTLSizeMake((NSUInteger)threadgroup_x, (NSUInteger)threadgroup_y, 1);
        [encoder dispatchThreadgroups:numThreadgroups threadsPerThreadgroup:tgSize];
        [encoder endEncoding];
        [cmdBuf commit];
        [cmdBuf waitUntilCompleted];
    }
}

@interface FastDLMSBatch : NSObject
@property(strong) id<MTLCommandBuffer> commandBuffer;
@property(strong) id<MTLComputeCommandEncoder> encoder;
@end

@implementation FastDLMSBatch
@end

mtl_batch_t mtl_batch_begin(mtl_queue_t queue_h) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)queue_h;
        FastDLMSBatch *batch = [FastDLMSBatch new];
        batch.commandBuffer = [queue commandBuffer];
        batch.encoder = [batch.commandBuffer computeCommandEncoder];
        return (__bridge_retained void *)batch;
    }
}

void mtl_batch_encode_1d(mtl_batch_t batch_h, mtl_pipeline_t pipeline_h,
                          mtl_buffer_t *buffers, size_t *offsets, int num_buffers,
                          long grid_size, long threadgroup_size) {
    @autoreleasepool {
        FastDLMSBatch *batch = (__bridge FastDLMSBatch *)batch_h;
        id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipeline_h;
        id<MTLComputeCommandEncoder> encoder = batch.encoder;

        [encoder setComputePipelineState:pipeline];
        bind_buffers(encoder, buffers, offsets, num_buffers);

        if (threadgroup_size > (long)pipeline.maxTotalThreadsPerThreadgroup) {
            threadgroup_size = (long)pipeline.maxTotalThreadsPerThreadgroup;
        }
        if (threadgroup_size < 1) {
            threadgroup_size = 1;
        }
        MTLSize gridSize = MTLSizeMake((NSUInteger)grid_size, 1, 1);
        MTLSize tgSize = MTLSizeMake((NSUInteger)threadgroup_size, 1, 1);
        [encoder dispatchThreads:gridSize threadsPerThreadgroup:tgSize];
    }
}

void mtl_batch_encode_threadgroups_2d(mtl_batch_t batch_h, mtl_pipeline_t pipeline_h,
                                       mtl_buffer_t *buffers, size_t *offsets, int num_buffers,
                                       long threadgroups_x, long threadgroups_y,
                                       long threadgroup_x, long threadgroup_y) {
    @autoreleasepool {
        FastDLMSBatch *batch = (__bridge FastDLMSBatch *)batch_h;
        id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)pipeline_h;
        id<MTLComputeCommandEncoder> encoder = batch.encoder;

        [encoder setComputePipelineState:pipeline];
        bind_buffers(encoder, buffers, offsets, num_buffers);

        MTLSize numThreadgroups = MTLSizeMake((NSUInteger)threadgroups_x, (NSUInteger)threadgroups_y, 1);
        MTLSize tgSize = MTLSizeMake((NSUInteger)threadgroup_x, (NSUInteger)threadgroup_y, 1);
        [encoder dispatchThreadgroups:numThreadgroups threadsPerThreadgroup:tgSize];
    }
}

void mtl_batch_commit(mtl_batch_t batch_h) {
    @autoreleasepool {
        FastDLMSBatch *batch = (__bridge FastDLMSBatch *)batch_h;
        [batch.encoder endEncoding];
        [batch.commandBuffer commit];
    }
}

void mtl_batch_wait(mtl_batch_t batch_h) {
    @autoreleasepool {
        FastDLMSBatch *batch = (__bridge FastDLMSBatch *)batch_h;
        [batch.commandBuffer waitUntilCompleted];
    }
}

size_t mtl_phys_footprint(void) {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) != KERN_SUCCESS) {
        return 0;
    }
    return (size_t)info.phys_footprint;
}

void mtl_release(void *handle) {
    if (handle == NULL) {
        return;
    }
    id obj = (__bridge_transfer id)handle;
    (void)obj; /* ARC releases obj when this scope exits */
}

void mtl_free_error(char *err) {
    free(err);
}
