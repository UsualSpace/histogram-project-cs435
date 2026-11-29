//Abdurrahman Alyajouri

#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <time.h>
#include <stdlib.h>
#include <cuda.h>
#include <cuda/atomic>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#ifndef EXIT_SUCCESS
#define EXIT_SUCCESS 0
#endif

#ifndef EXIT_FAILURE
#define EXIT_FAILURE 1
#endif

#define HIST_ARGS char* image, unsigned int* bins, unsigned int n

void histogram_sequential(HIST_ARGS);
__global__ void histogram_naive(HIST_ARGS);
__global__ void histogram_atomic(HIST_ARGS);
int has_extension(const char* path);
void cleanup(void);

int used_stbi = 0;
char* image;
char error[4096];
unsigned int    *bins_sequential_H, 
                *bins_sequential_D, 
                *bins_naive_H, 
                *bins_naive_D, 
                *bins_atomic_H, 
                *bins_atomic_D,
                *image_D;


int main(int argc, char** argv) {
    if(argc < 2 || argc < 3) {
        fprintf(
            stderr, 
            "Must include an input image path (assumed to be single channel with 8-bit depth) and an output summary path in that order. Ex: ./%s ./image.png ./output.txt\n", 
            argv[0]
        );
    }

    const char* image_path = argv[1];
    const char* output_path = argv[2];

    char* image = NULL;
    unsigned int pixel_count = 0;

    //Read image file byte array.
    if(!get_extension(image_path)) { 
        //Interpret as raw byte sequence.
        int fd = open(image_path, O_RDONLY);
        if(fd == -1) {
            perror(sprintf(error, "Failed to open file at path: %s\n", image_path));
            return EXIT_FAILURE;
        }

        char chunk[4096];
        ssize_t bytes;
        size_t offset = 0;
        while((bytes = read(fd, chunk, 4096)) > 0) {
            char* tmp = (char*)realloc(image, pixel_count + bytes);

            if(tmp == NULL) {
                fprintf(stderr, "Failed to read file at path: %s\n", image_path);
                close(fd);
                free(image);
                return EXIT_FAILURE;
            }

            image = tmp;

            memcpy(image + offset, chunk, bytes);
            pixel_count += bytes;
            offset += bytes;
        }

        if(bytes == -1) {
            perror(sprintf(error, "Failed to read file at path: %s\n", image_path));
            close(fd);
            return EXIT_FAILURE;
        }

        close(fd);
    } else {
        //Interpret as formatted image, use stb_image tool to read various image formats.
        int width, height, channels;
        unsigned char* image = stbi_load(image_path, &width, &height, &channels, 1);
        pixel_count = width * height; 

        if(!image) {
            fprintf(stderr, "Failed to load image: %s\n", stbi_failure_reason());
            return EXIT_FAILURE;
        }

        used_stbi = 1;
    }

    //Prepare bins, images are assumed to be 1 byte per pixel. 
    unsigned int byte_count = sizeof(unsigned_int) * 256;
    bins_sequential_H = malloc(byte_count);
    bins_naive_H = malloc(byte_count);
    bins_atomic_H = malloc(byte_count);

    if(!bins_sequential_H || !bins_naive_H || !bins_atomic_H) {
        fprintf(stderr, "Failed to allocate bin memory on host\n");
    }
    
    cudaError_t err;
    err = cudaMalloc((void**) bins_sequential_D, byte_count);
    if(err != cudaSuccess) {
        fprintf(stderr, "Failed to allocate bins for histogram_sequential on device: %s\n", cudaGetErrorString(err));
        cleanup();
        return EXIT_FAILURE;
    }

    err cudaMalloc((void**) bins_naive_D, byte_count);
    if(err != cudaSuccess) {
        fprintf(stderr, "Failed to allocate bins for histogram_naive on device: %s\n", cudaGetErrorString(err));
        cleanup();
        return EXIT_FAILURE;
    }

    err = cudaMalloc((void**) bins_atomic_D, byte_count);
    if(err != cudaSuccess) {
        fprintf(stderr, "Failed to allocate bins for histogram_atomic on device: %s\n", cudaGetErrorString(err));
        cleanup();
        return EXIT_FAILURE;
    }

    for(int i = 0; i < 256; ++i) {
        bins_sequential_H[i] = 0;
        bins_naive_H[i] = 0;
        bins_atomic_H[i] = 0;
    }

    cudaMemcpy(bins_naive_D, bins_naive_H, byte_count, cudaMemcpyHostToDevice);
    cudaMemcpy(bins_atomic_D, bins_atomic_H, byte_count, cudaMemcpyHostToDevice);

    //Prepare image transfer to device.
    err = cudaMalloc((void**) image_D, pixel_count);
    if(err != cudaSuccess) {
        fprintf(stderr, "Failed to transfer image at path \"%s\" to device: %s\n", image_path, cudaGetErrorString(err));
        cleanup();
        return EXIT_FAILURE;
    }

    cudaMemcpy(image_D, image, pixel_count, cudaMemcpyHostToDevice);

    //Begin execution and timings.
    struct timespec start_h, stop_h;
    cudaEvent_t start_d, stop_d;
    int threads = 256;
    int blocks = (pixel_count + threads - 1) / threads;
    
    cudaEventCreate(&start_d);
    cudaEventCreate(&stop_d);

    double histogram_sequential_elapsed_ms;
    float histogram_naive_elapsed_ms;
    float histogram_atomic_elapsed_ms;

    //Time sequential histogram.
    clock_gettime(CLOCK_MONOTONIC, &start_h);
    histogram_sequential(image, bins_sequential_H, pixel_count);
    clock_gettime(CLOCK_MONOTONIC, &stop_h);

    histogram_sequential_elapsed_ms = 
        (stop_h.tv_sec - start_h.tv_sec) * 1000.0 + 
        (stop_h.tv_nsec - start_h.tv_nsec) / 1000000.0;

    //Time naive histogram.
    cudaEventRecord(start_d);
    histogram_naive<<<blocks, threads>>>(image_D, bins_naive_D, pixel_count);
    cudaEventRecord(stop_d);
    cudaEventSynchronize(stop_d);
    cudaEventElapsedTime(&histogram_naive_elapsed_ms, start_d, stop_d);

    //Time atomic histogram.
    cudaEventRecord(start_d);
    histogram_atomic<<<blocks, threads>>>(image_D, bins_atomic_D, pixel_count); 
    cudaEventRecord(stop_d);
    cudaEventSynchronize(stop_d);
    cudaEventElapsedTime(&histogram_atomic_elapsed_ms, start_d, stop_d);

    //Cleanup events.
    cudaEventDestroy(start_d);
    cudaEventDestroy(stop_d);

    //Transfer data back from device.
    cudaMemcpy(bins_naive_H, bins_naive_D, byte_count, cudaMemcpyDeviceToHost);
    cudaMemcpy(bins_atomic_D, bins_atomic_H, byte_count, cudaMemcpyDeviceToHost);

    //Construct summary of findings, output to new file at output_path.
    int fd = open(output_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if(fd == -1) {
        perror(sprintf(error, "Failed to open output file at path: %s\n", output_path));
        cleanup();
        return EXIT_FAILURE;
    }
    
    //Summary for histogram sequential
    dprintf(fd, "%f\n", histogram_sequential_elapsed_ms);
    for(int i = 0; i < 256; ++i) {
        dprintf(fd, "%d\n", bins_sequential_H[i]);
    }

    //Summary for histogram naive
    dprintf(fd, "%f\n", histogram_naive_elapsed_ms);
    for(int i = 0; i < 256; ++i) {
        dprintf(fd, "%d\n", bins_naive_H[i]);
    }

    //Summary for histogram atomic
    dprintf(fd, "%f\n", histogram_atomic_elapsed_ms);
    for(int i = 0; i < 256; ++i) {
        dprintf(fd, "%d\n", bins_atomic_H[i]);
    }

    //Cleanup resources.
    cleanup(); 

    return EXIT_SUCCESS;
}

void histogram_sequential(HIST_ARGS) {
    for(unsigned int i = 0; i < n; ++i) {
        unsigned char b = image[i];
        ++bins[b];
    }
}

__global__ void histogram_naive(HIST_ARGS) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) {
        unsigned char b = image[i];
        ++bins[b];
    }
}

__global__ void histogram_atomic(HIST_ARGS) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) {
        unsigned char b = image[i];
        cuda::atomic_ref<unsigned int, cuda::thread_scope_device> bins_ref(bins[b]);
        bins_ref.fetch_add(1, cuda::memory_order_relaxed);
    }
}

int has_extension(const char* path) {
    int path_length = strlen(path);
    int i = 0; 
    while(i < strlen(path) && path[i] != '.') ++i;

    if(i == path_length - 1) return 0;

    return 1;
}

void cleanup(void) {
    if(used_stbi) {
        stbi_image_free(image);
    } else {
        free(image);
    }

    free(bins_sequential_H);
    free(bins_naive_H);
    free(bins_atomic_H);

    cudaFree(bins_naive_D);
    cudaFree(bins_atomic_D);
    cudaFree(image_D);
}
