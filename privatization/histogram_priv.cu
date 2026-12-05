// ./histogram_priv [filename] [width] [height] [histogram option]
#include <stdlib.h>
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <stdio.h>
#include <string>
#include <fstream>
#include <cuda_profiler_api.h>
#include "json.hpp"
using json = nlohmann::json;

#define DEFAULT_WH 100
#define THREADS 1024
#define NUM_BINS 256
#define DEFAULT_ITERS 3
#define COARSE_FACTOR 8

#define CUDACHECK(err)                                                                                                 \
    do {                                                                                                               \
        cuda_check((err), __FILE__, __LINE__);                                                                         \
    } while (false)
inline void cuda_check(cudaError_t error_code, const char* file, int line) {
    if (error_code != cudaSuccess) {
        fprintf(stderr, "CUDA Error %d: %s. In file '%s' on line %d\n", error_code, cudaGetErrorString(error_code),
                file, line);
        fflush(stderr);
        exit(error_code);
    }
}

enum options {
    BASIC,
    SHARED,
    COARSE,
    HOST
};

struct TimingResult {
    int   alg;    // algorithm/kernel ID
    int   iters;  // number of kernel launches timed
    float time;   // elapsed milliseconds from cudaEventElapsedTime
    std::string image;  // input file name the run used
    int   width  = 0;   // image width in pixels
    int   height = 0;   // image height in pixels
    int   cf     = 0;   // coarse factor; 0 = not the coarse kernel (field omitted from JSON)
};

bool appendTimingJsonLib(const char* path, const TimingResult& r)
{
    json records = json::array();
    {
        std::ifstream in(path);
        if (in.good() && in.peek() != std::ifstream::traits_type::eof()) {
            try {
                in >> records;
            } catch (const json::parse_error& e) {
                fprintf(stderr, "%s is not valid JSON (%s); record not written\n", path, e.what());
                return false;
            }
            if (!records.is_array()) {
                fprintf(stderr, "%s is not a JSON array; record not written\n", path);
                return false;
            }
        }
    }

    json rec = {
        {"alg",   r.alg},
        {"iters", r.iters},
        {"time",  r.time},
        {"image", r.image},
        {"size",  std::to_string(r.width) + "x" + std::to_string(r.height)}
    };
    if (r.cf > 0) rec["cf"] = r.cf;
    records.push_back(rec);

    std::ofstream out(path);
    if (!out) { perror(path); return false; }
    out << records.dump(2) << '\n';
    return out.good();
}

double now_seconds()
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}  

void bins_output(const unsigned int* bins) {
    printf("Output of populated bins:\n");
    for(int i = 0; i < NUM_BINS; i++) {
        printf("Bin %d : %d\n", i, bins[i]);
    }
}

void naive_histogram(unsigned char* image, unsigned int* bins, int w, int h) {
    for (unsigned int i = 0; i < w * h; ++i) {
        unsigned char b = image[i];
        ++bins[b];
    }
}

__global__ void basic_priv_histogram(unsigned char* image, unsigned int* bins_pool, unsigned int* bins, int width, int height) {
    unsigned int* priv_bins = &bins_pool[blockIdx.x * NUM_BINS];

    int i = threadIdx.x + blockDim.x * blockIdx.x;
    if(i < width*height) {
        unsigned char b = image[i];
        cuda::atomic_ref<unsigned int, cuda::thread_scope_block> priv_bins_ref(priv_bins[b]);
        priv_bins_ref.fetch_add(1, cuda::memory_order_relaxed);
    }
    __syncthreads();

    for(unsigned int b = threadIdx.x; b < NUM_BINS; b += blockDim.x) {
        if(priv_bins[b] > 0) {
            cuda::atomic_ref<unsigned int, cuda::thread_scope_device> bins_ref(bins[b]);
            bins_ref.fetch_add(priv_bins[b], cuda::memory_order_relaxed);
        }
    }
}

__global__ void shared_priv_histogram(unsigned char* image, unsigned int* bins, int width, int height) {
   
    int i = threadIdx.x + blockDim.x * blockIdx.x;
    __shared__ unsigned int priv_bins[NUM_BINS];

    // Private bins init
    for(unsigned int b = threadIdx.x; b < NUM_BINS; b += blockDim.x) {
        priv_bins[b] = 0;
    }
    __syncthreads();

    // Thread block histogram incrementation
    if(i < width*height) {
        unsigned char b = image[i];
        cuda::atomic_ref<unsigned int, cuda::thread_scope_block> priv_bins_ref(priv_bins[b]);
        priv_bins_ref.fetch_add(1, cuda::memory_order_relaxed);
    }
    __syncthreads();

    // Global bins sum
    for(unsigned int b = threadIdx.x; b < NUM_BINS; b += blockDim.x) {
        if(priv_bins[b] > 0) {
            cuda::atomic_ref<unsigned int, cuda::thread_scope_device> bins_ref(bins[b]);
            bins_ref.fetch_add(priv_bins[b], cuda::memory_order_relaxed);
        }
    }
}


__global__ void coarse_priv_histogram(unsigned char* image, unsigned int* bins, int width, int height) {
    
    __shared__ unsigned int priv_bins[NUM_BINS];
    // Private bins init
    for(unsigned int b = threadIdx.x; b < NUM_BINS; b += blockDim.x) {
        priv_bins[b] = 0;
    }
    __syncthreads();

    unsigned int segment = COARSE_FACTOR*blockIdx.x*blockDim.x;
    for(unsigned int c = 0; c < COARSE_FACTOR; ++c) {
        unsigned int i = segment + c * blockDim.x + threadIdx.x;
    // Thread block histogram incrementation
        if(i < width*height) {
            unsigned char b = image[i];
            cuda::atomic_ref<unsigned int, cuda::thread_scope_block> priv_bins_ref(priv_bins[b]);
            priv_bins_ref.fetch_add(1, cuda::memory_order_relaxed);
        }
    }
    __syncthreads();

    // Global bins sum
    for(unsigned int b = threadIdx.x; b < NUM_BINS; b += blockDim.x) {
        if(priv_bins[b] > 0) {
            cuda::atomic_ref<unsigned int, cuda::thread_scope_device> bins_ref(bins[b]);
            bins_ref.fetch_add(priv_bins[b], cuda::memory_order_relaxed);
        }
    }
}
// 4k: 3648 2736
// 8k: 7680 4320
int main(int argc, const char* argv[]) {
    int width, height = 0;
    const char* fname = nullptr;
    int iters = DEFAULT_ITERS;
    int option = options::BASIC;
    int verbose = 0;
    if(argc < 5) {
        fprintf(stderr, "Filename (.ppm, .pgm, or other single channel raw byte files) and size must be provided\n");
    }
    else {
        fname =  argv[1];
        width = atoi(argv[2]);
        height = atoi(argv[3]);
        option = atoi(argv[4]);
    }

    if(argc > 5) {
        verbose = 1;
    }
    
    if(!fname) {
        fprintf(stderr, "Must provide filename of type .pgm, .ppm, or any raw byte file\n");
        return 1;
    }
    else if(!width || !height) {
        fprintf(stderr, "Must provide file size Width and Height\n");
        return 1;
    }

    // Host init
    unsigned char* image_h;
    unsigned int* bins_h;
    unsigned int *global_bins_h;
    
    // Device init
    unsigned char* image_d;
    unsigned int* bins_d;
    unsigned int* global_bins_d;

    int n = width * height;
    int grid_size = ceil((n + (THREADS-1)) / THREADS); // Device grid size
    int num_priv_bins = grid_size * sizeof(int) * NUM_BINS; // Number of bins grid-wide **Should be named like num_histograms**
    int d = COARSE_FACTOR * THREADS; // interleaved partitioning per thread work
    int bytes = NUM_BINS * sizeof(unsigned int);
    // Host memory allocation and init
    image_h = (unsigned char*)malloc(n);
    bins_h = (unsigned int*)malloc(grid_size * bytes);
    global_bins_h = (unsigned int*)malloc(bytes);

    if(!image_h || !bins_h || !global_bins_h) {
        fprintf(stderr, "Failed to allocate host-side data\n");
        return 1;
    }

    // File open/read/close
    if(verbose) {
        printf("Reading %s of size %dx%d\n", fname, width, height);
    }
    FILE* f = fopen(fname, "rb");
    if(!f) {
        fprintf(stderr, "Could not open %s\n", fname);
        return 1;
    }
    size_t read_count = fread(image_h, 1, n, f);
    fclose(f);
    if(read_count != (size_t)n) {
        fprintf(stderr, "Read %zu bytes from %s, expected %d\n", read_count, fname, n);
        return 1;
    }

    cudaError_t err;
    cudaEvent_t startKern, stopKern;
    cudaEventCreate(&startKern);
    cudaEventCreate(&stopKern);
    float avgTime = 0;
    float total = 0;
    
    dim3 grid(grid_size, 1, 1);
    dim3 threads(THREADS, 1, 1);
    dim3 coarse_grid(ceil((n + (d - 1)) / (d)), 1, 1);
    
    // Warming up GPU with cold start
    if(verbose) {
        printf("Warming up GPU...\n");
    }
    CUDACHECK(cudaMalloc((void**)&image_d, n));
    CUDACHECK(cudaMalloc((void**)&bins_d, num_priv_bins));
    CUDACHECK(cudaMalloc((void**)&global_bins_d, bytes));
    
    CUDACHECK(cudaMemset(bins_d, 0, num_priv_bins));
    CUDACHECK(cudaMemset(global_bins_d, 0, bytes));
    CUDACHECK(cudaMemcpy(image_d, image_h, n, cudaMemcpyHostToDevice));

    if(option == options::BASIC) {
        basic_priv_histogram<<<grid, threads>>>(image_d, bins_d, global_bins_d, width, height);
    }
    else if(option == options::SHARED) {
        shared_priv_histogram<<<grid, threads>>>(image_d, global_bins_d, width, height);
    }
    else if(option == options::COARSE) {
        coarse_priv_histogram<<<coarse_grid, threads>>>(image_d, global_bins_d, width, height);
    }

    CUDACHECK(cudaGetLastError());
    CUDACHECK(cudaDeviceSynchronize());

    memset(global_bins_h, 0, sizeof(int) * NUM_BINS);  // Clear results for verbose printing
    
    cudaProfilerStart();
    if(verbose) {
        printf("Starting %d iterations\n", iters);
    }
    for(int its = 0; its < DEFAULT_ITERS; ++its) {
        float sum = 0;
        if(option != options::HOST) {
            // Reset each iteration
            if(verbose) {
                printf("Refrehing bins...");
            }
            CUDACHECK(cudaMemset(bins_d, 0, num_priv_bins));
            CUDACHECK(cudaMemset(global_bins_d, 0, bytes));
        }
        if(option == options::HOST) {
            double start = now_seconds();
            naive_histogram(image_h, global_bins_h, width, height);
            double stop = now_seconds();
            sum += (stop - start) * 1000;
        }
        else {
            if(option == options::BASIC) {
                cudaEventRecord(startKern, 0);

                CUDACHECK(cudaMemcpy(image_d, image_h, n, cudaMemcpyHostToDevice));
                
                basic_priv_histogram<<<grid, threads>>>(image_d, bins_d, global_bins_d, width, height);
                CUDACHECK(cudaGetLastError());
                cudaDeviceSynchronize();
                CUDACHECK(cudaMemcpy(global_bins_h, global_bins_d, bytes, cudaMemcpyDeviceToHost));
                cudaEventRecord(stopKern, 0);
                cudaEventSynchronize(stopKern);

                if(verbose) {
                    bins_output(global_bins_h);
                }

                memset(global_bins_h, 0, bytes);  // Clear results for verbose printing
            }
            else if(option == options::SHARED) {
                cudaEventRecord(startKern, 0);

                CUDACHECK(cudaMemcpy(image_d, image_h, n, cudaMemcpyHostToDevice));
                
                shared_priv_histogram<<<grid, threads>>>(image_d, global_bins_d, width, height);
                CUDACHECK(cudaGetLastError());
                cudaDeviceSynchronize();
                CUDACHECK(cudaMemcpy(global_bins_h, global_bins_d, bytes, cudaMemcpyDeviceToHost));
                cudaEventRecord(stopKern, 0);
                cudaEventSynchronize(stopKern);

                if(verbose) {
                    bins_output(global_bins_h);
                }

                memset(global_bins_h, 0, bytes);  // Clear results for verbose printing
            }
            else {
                cudaEventRecord(startKern, 0);

                CUDACHECK(cudaMemcpy(image_d, image_h, n, cudaMemcpyHostToDevice));

                coarse_priv_histogram<<<coarse_grid, threads>>>(image_d, global_bins_d, width, height);
                CUDACHECK(cudaGetLastError());
                cudaDeviceSynchronize();
                CUDACHECK(cudaMemcpy(global_bins_h, global_bins_d, bytes, cudaMemcpyDeviceToHost));
                cudaEventRecord(stopKern, 0);
                cudaEventSynchronize(stopKern);
                
                if(verbose) {
                    bins_output(global_bins_h);
                }

                memset(global_bins_h, 0, bytes);
            }
            cudaEventElapsedTime(&sum, startKern, stopKern);
        }
       
        total += sum;
    }

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "Error: %s (%s)\n",
                cudaGetErrorString(err), cudaGetErrorName(err));
        return 1;
    }

    cudaProfilerStop();
    avgTime = total / iters;
    printf("Average kernel time: %f ms\n", avgTime);
    TimingResult results = {option, iters, avgTime};
    results.image  = fname;
    results.width  = width;
    results.height = height;
    results.cf     = (option == options::COARSE) ? COARSE_FACTOR : 0;
    appendTimingJsonLib("timings.json", results);
    
    // Cleanup
    cudaEventDestroy(startKern);
    cudaEventDestroy(stopKern);
    
    if(option == 0) {
        CUDACHECK(cudaFree(image_d));
        CUDACHECK(cudaFree(bins_d));
        CUDACHECK(cudaFree(global_bins_d));
    }
    else {
        CUDACHECK(cudaFree(image_d));
        CUDACHECK(cudaFree(global_bins_d));
    }
    free(image_h);
    free(bins_h);
    free(global_bins_h);

    return 0;
}