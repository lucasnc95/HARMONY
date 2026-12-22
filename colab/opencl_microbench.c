/*
 * HARMONY Colab Pre-Cluster Validation: OpenCL-only session microbenchmark helper.
 *
 * Issue #36 / #51: measures H2D/D2H throughput (common malloc vs pinned
 * CL_MEM_ALLOC_HOST_PTR/mapped host memory), kernel launch/sync latency,
 * host memcpy throughput, and local filesystem write/read throughput on the
 * same OpenCL ICD/toolchain stack as the HARMONY workloads. No PyTorch/CUDA.
 *
 * When both OpenCL GPU and OpenCL CPU devices are available (default
 * --device-type all), top-level keys remain backward compatible (GPU primary)
 * and a nested "cpu" object records OpenCL CPU device measurements alongside
 * GPU. On GPU-only hosts, "cpu" records {"available": false, "reason": ...}.
 *
 * Build:
 *   cc -O2 -Wall -Wextra -std=c11 -DCL_TARGET_OPENCL_VERSION=120 \
 *      colab/opencl_microbench.c -o opencl_microbench -lOpenCL
 *
 * Output: JSON object on stdout matching colab/session_audit.py MICROBENCH_KEYS.
 */

#define _POSIX_C_SOURCE 200809L
#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif

#include <CL/cl.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>
#include <unistd.h>

static const char *EMPTY_KERNEL_SRC =
    "__kernel void harmony_noop(__global int *out) { (void)out; }\n";

typedef struct {
    int warmup;
    int reps;
    int launch_iters;
    size_t transfer_bytes;
    size_t fs_bytes;
    const char *fs_dir;
} ProbeConfig;

typedef struct {
    int ok;
    int is_gpu;
    int include_host_and_fs;
    int reps;
    char plat_name[256];
    char plat_ver[256];
    char dev_name[256];
    char error_msg[256];
    double *h2d_common;
    double *d2h_common;
    double *h2d_pinned;
    double *d2h_pinned;
    double *k_launch;
    double *k_sync;
    double *host_mc;
    double *fs_write;
    double *fs_read;
} DeviceProbeResult;

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void json_escape(const char *s, FILE *out) {
    fputc('"', out);
    for (const unsigned char *p = (const unsigned char *)s; p && *p; ++p) {
        switch (*p) {
            case '"':  fputs("\\\"", out); break;
            case '\\': fputs("\\\\", out); break;
            case '\b': fputs("\\b", out); break;
            case '\f': fputs("\\f", out); break;
            case '\n': fputs("\\n", out); break;
            case '\r': fputs("\\r", out); break;
            case '\t': fputs("\\t", out); break;
            default:
                if (*p < 0x20) {
                    fprintf(out, "\\u%04x", *p);
                } else {
                    fputc((int)*p, out);
                }
        }
    }
    fputc('"', out);
}

static void emit_fatal(const char *msg) {
    fputs("{\"meta\":{\"warmup\":0,\"repetitions\":0,\"probe\":\"builtin:colab/opencl_microbench.c\",\"fatal_error\":", stdout);
    json_escape(msg ? msg : "unknown error", stdout);
    fputs("}}\n", stdout);
}

static void print_samples_entry(const char *indent, const char *key, const char *unit,
                                const double *vals, int n, int trailing_comma) {
    printf("%s\"%s\": {\"unit\": \"%s\", \"samples\": [", indent, key, unit);
    for (int i = 0; i < n; ++i) {
        if (i > 0) {
            fputs(", ", stdout);
        }
        printf("%.6f", vals[i]);
    }
    printf("]}%s\n", trailing_comma ? "," : "");
}

static int parse_int_arg(const char *val, int min_val, int *out) {
    char *end = NULL;
    long v = strtol(val, &end, 10);
    if (!val[0] || (end && *end) || v < min_val || v > 1000000000L) {
        return -1;
    }
    *out = (int)v;
    return 0;
}

static int parse_size_arg(const char *val, size_t min_val, size_t *out) {
    char *end = NULL;
    unsigned long long v = strtoull(val, &end, 10);
    if (!val[0] || (end && *end) || v < (unsigned long long)min_val) {
        return -1;
    }
    *out = (size_t)v;
    return 0;
}

static int find_device_by_type(const cl_platform_id *platforms, cl_uint num_platforms,
                               cl_device_type wanted, cl_platform_id *out_plat,
                               cl_device_id *out_dev, int *out_is_gpu) {
    for (cl_uint i = 0; i < num_platforms; ++i) {
        cl_device_id dev = NULL;
        if (clGetDeviceIDs(platforms[i], wanted, 1, &dev, NULL) == CL_SUCCESS && dev) {
            *out_plat = platforms[i];
            *out_dev = dev;
            cl_device_type dtype = 0;
            if (clGetDeviceInfo(dev, CL_DEVICE_TYPE, sizeof(dtype), &dtype, NULL) == CL_SUCCESS) {
                *out_is_gpu = (dtype & CL_DEVICE_TYPE_GPU) ? 1 : 0;
            } else {
                *out_is_gpu = (wanted == CL_DEVICE_TYPE_GPU) ? 1 : 0;
            }
            return 1;
        }
    }
    return 0;
}

static int write_all(int fd, const unsigned char *buf, size_t nbytes) {
    size_t off = 0;
    while (off < nbytes) {
        ssize_t w = write(fd, buf + off, nbytes - off);
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        off += (size_t)w;
    }
    return 0;
}

static int read_all(int fd, unsigned char *buf, size_t nbytes) {
    size_t off = 0;
    while (off < nbytes) {
        ssize_t r = read(fd, buf + off, nbytes - off);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            return -1;
        }
        if (r == 0) {
            return -1;
        }
        off += (size_t)r;
    }
    return 0;
}

static void free_probe_result(DeviceProbeResult *res) {
    free(res->h2d_common);
    free(res->d2h_common);
    free(res->h2d_pinned);
    free(res->d2h_pinned);
    free(res->k_launch);
    free(res->k_sync);
    free(res->host_mc);
    free(res->fs_write);
    free(res->fs_read);
    memset(res, 0, sizeof(*res));
}

static void set_probe_error(DeviceProbeResult *res, const char *msg) {
    res->ok = 0;
    snprintf(res->error_msg, sizeof(res->error_msg), "%s", msg ? msg : "unknown error");
}

static void run_device_probe(cl_platform_id plat, cl_device_id dev, int is_gpu,
                             int include_host_and_fs, const ProbeConfig *cfg,
                             DeviceProbeResult *res) {
    const int warmup = cfg->warmup;
    const int reps = cfg->reps;
    const int launch_iters = cfg->launch_iters;
    const size_t transfer_bytes = cfg->transfer_bytes;
    const size_t fs_bytes = cfg->fs_bytes;
    const char *fs_dir = cfg->fs_dir;
    memset(res, 0, sizeof(*res));
    res->is_gpu = is_gpu;
    res->include_host_and_fs = include_host_and_fs;
    res->reps = reps;
    snprintf(res->plat_name, sizeof(res->plat_name), "unknown");
    snprintf(res->plat_ver, sizeof(res->plat_ver), "unknown");
    snprintf(res->dev_name, sizeof(res->dev_name), "unknown");

    clGetPlatformInfo(plat, CL_PLATFORM_NAME, sizeof(res->plat_name) - 1, res->plat_name, NULL);
    clGetPlatformInfo(plat, CL_PLATFORM_VERSION, sizeof(res->plat_ver) - 1, res->plat_ver, NULL);
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(res->dev_name) - 1, res->dev_name, NULL);

    cl_context ctx = NULL;
    cl_command_queue queue = NULL;
    cl_program prog = NULL;
    cl_kernel kernel = NULL;
    cl_mem dev_buf = NULL;
    cl_mem pinned_buf = NULL;
    cl_mem out_flag = NULL;
    void *pinned_ptr = NULL;
    unsigned char *host_src = NULL;
    unsigned char *host_dst = NULL;
    char tmp_path[1024];
    tmp_path[0] = '\0';
    int tmp_fd = -1;

    cl_int err = CL_SUCCESS;
    const cl_context_properties ctx_props[3] = {
        CL_CONTEXT_PLATFORM,
        (cl_context_properties)plat,
        0,
    };
    ctx = clCreateContext(plat ? ctx_props : NULL, 1, &dev, NULL, NULL, &err);
    if (!ctx || err != CL_SUCCESS) {
        set_probe_error(res, "clCreateContext failed");
        goto cleanup;
    }
    queue = clCreateCommandQueue(ctx, dev, 0, &err);
    if (!queue || err != CL_SUCCESS) {
        set_probe_error(res, "clCreateCommandQueue failed");
        goto cleanup;
    }

    size_t src_len = strlen(EMPTY_KERNEL_SRC);
    prog = clCreateProgramWithSource(ctx, 1, &EMPTY_KERNEL_SRC, &src_len, &err);
    if (!prog || err != CL_SUCCESS) {
        set_probe_error(res, "clCreateProgramWithSource failed");
        goto cleanup;
    }
    err = clBuildProgram(prog, 1, &dev, NULL, NULL, NULL);
    if (err != CL_SUCCESS) {
        set_probe_error(res, "clBuildProgram failed for noop kernel");
        goto cleanup;
    }
    kernel = clCreateKernel(prog, "harmony_noop", &err);
    if (!kernel || err != CL_SUCCESS) {
        set_probe_error(res, "clCreateKernel failed");
        goto cleanup;
    }

    out_flag = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(int), NULL, &err);
    if (!out_flag || err != CL_SUCCESS) {
        set_probe_error(res, "clCreateBuffer(out_flag) failed");
        goto cleanup;
    }
    err = clSetKernelArg(kernel, 0, sizeof(cl_mem), &out_flag);
    if (err != CL_SUCCESS) {
        set_probe_error(res, "clSetKernelArg failed");
        goto cleanup;
    }

    size_t max_buf = (include_host_and_fs && fs_bytes > transfer_bytes) ? fs_bytes : transfer_bytes;
    host_src = (unsigned char *)malloc(max_buf);
    host_dst = (unsigned char *)malloc(max_buf);
    res->h2d_common = (double *)calloc((size_t)reps, sizeof(double));
    res->d2h_common = (double *)calloc((size_t)reps, sizeof(double));
    res->h2d_pinned = (double *)calloc((size_t)reps, sizeof(double));
    res->d2h_pinned = (double *)calloc((size_t)reps, sizeof(double));
    res->k_launch = (double *)calloc((size_t)reps, sizeof(double));
    res->k_sync = (double *)calloc((size_t)reps, sizeof(double));
    if (include_host_and_fs) {
        res->host_mc = (double *)calloc((size_t)reps, sizeof(double));
        res->fs_write = (double *)calloc((size_t)reps, sizeof(double));
        res->fs_read = (double *)calloc((size_t)reps, sizeof(double));
    }
    if (!host_src || !host_dst || !res->h2d_common || !res->d2h_common ||
        !res->h2d_pinned || !res->d2h_pinned || !res->k_launch || !res->k_sync ||
        (include_host_and_fs && (!res->host_mc || !res->fs_write || !res->fs_read))) {
        set_probe_error(res, "Host allocation failed");
        goto cleanup;
    }
    memset(host_src, 0x5A, max_buf);
    memset(host_dst, 0x00, max_buf);

    dev_buf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, transfer_bytes, NULL, &err);
    if (!dev_buf || err != CL_SUCCESS) {
        set_probe_error(res, "clCreateBuffer(dev_buf) failed");
        goto cleanup;
    }
    pinned_buf = clCreateBuffer(
        ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, transfer_bytes, NULL, &err
    );
    if (!pinned_buf || err != CL_SUCCESS) {
        set_probe_error(res, "clCreateBuffer(CL_MEM_ALLOC_HOST_PTR) failed");
        goto cleanup;
    }
    pinned_ptr = clEnqueueMapBuffer(
        queue, pinned_buf, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE,
        0, transfer_bytes, 0, NULL, NULL, &err
    );
    if (!pinned_ptr || err != CL_SUCCESS) {
        set_probe_error(res, "clEnqueueMapBuffer failed");
        goto cleanup;
    }
    memcpy(pinned_ptr, host_src, transfer_bytes);

    int total = warmup + reps;
    size_t gsize = 1;

    /* 1. H2D / D2H common malloc buffer */
    for (int i = 0; i < total; ++i) {
        double t0 = now_s();
        err = clEnqueueWriteBuffer(queue, dev_buf, CL_TRUE, 0, transfer_bytes, host_src, 0, NULL, NULL);
        double dt = now_s() - t0;
        if (err != CL_SUCCESS) {
            set_probe_error(res, "clEnqueueWriteBuffer(common) failed");
            goto cleanup;
        }
        if (i >= warmup) {
            res->h2d_common[i - warmup] = dt > 0.0 ? (double)transfer_bytes / dt : 0.0;
        }

        t0 = now_s();
        err = clEnqueueReadBuffer(queue, dev_buf, CL_TRUE, 0, transfer_bytes, host_dst, 0, NULL, NULL);
        dt = now_s() - t0;
        if (err != CL_SUCCESS) {
            set_probe_error(res, "clEnqueueReadBuffer(common) failed");
            goto cleanup;
        }
        if (i >= warmup) {
            res->d2h_common[i - warmup] = dt > 0.0 ? (double)transfer_bytes / dt : 0.0;
        }
    }

    /* 2. H2D / D2H pinned (CL_MEM_ALLOC_HOST_PTR mapped) buffer */
    for (int i = 0; i < total; ++i) {
        double t0 = now_s();
        err = clEnqueueWriteBuffer(queue, dev_buf, CL_TRUE, 0, transfer_bytes, pinned_ptr, 0, NULL, NULL);
        double dt = now_s() - t0;
        if (err != CL_SUCCESS) {
            set_probe_error(res, "clEnqueueWriteBuffer(pinned) failed");
            goto cleanup;
        }
        if (i >= warmup) {
            res->h2d_pinned[i - warmup] = dt > 0.0 ? (double)transfer_bytes / dt : 0.0;
        }

        t0 = now_s();
        err = clEnqueueReadBuffer(queue, dev_buf, CL_TRUE, 0, transfer_bytes, pinned_ptr, 0, NULL, NULL);
        dt = now_s() - t0;
        if (err != CL_SUCCESS) {
            set_probe_error(res, "clEnqueueReadBuffer(pinned) failed");
            goto cleanup;
        }
        if (i >= warmup) {
            res->d2h_pinned[i - warmup] = dt > 0.0 ? (double)transfer_bytes / dt : 0.0;
        }
    }

    /* 3. Kernel launch throughput (batched enqueue + single clFinish) */
    for (int i = 0; i < total; ++i) {
        double t0 = now_s();
        for (int k = 0; k < launch_iters; ++k) {
            err = clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &gsize, NULL, 0, NULL, NULL);
            if (err != CL_SUCCESS) {
                set_probe_error(res, "clEnqueueNDRangeKernel(launch) failed");
                goto cleanup;
            }
        }
        err = clFinish(queue);
        double dt = now_s() - t0;
        if (err != CL_SUCCESS) {
            set_probe_error(res, "clFinish(launch) failed");
            goto cleanup;
        }
        if (i >= warmup) {
            res->k_launch[i - warmup] = (dt * 1e6) / (double)launch_iters;
        }
    }

    /* 4. Kernel sync latency (single enqueue + clFinish) */
    for (int i = 0; i < total; ++i) {
        double t0 = now_s();
        err = clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &gsize, NULL, 0, NULL, NULL);
        if (err == CL_SUCCESS) {
            err = clFinish(queue);
        }
        double dt = now_s() - t0;
        if (err != CL_SUCCESS) {
            set_probe_error(res, "clEnqueueNDRangeKernel/clFinish(sync) failed");
            goto cleanup;
        }
        if (i >= warmup) {
            res->k_sync[i - warmup] = dt * 1e6;
        }
    }

    if (include_host_and_fs) {
        volatile unsigned char sink = 0;
        /* 5. Host memcpy throughput */
        for (int i = 0; i < total; ++i) {
            double t0 = now_s();
            memcpy(host_dst, host_src, transfer_bytes);
            sink ^= host_dst[i % transfer_bytes];
            double dt = now_s() - t0;
            if (i >= warmup) {
                res->host_mc[i - warmup] = dt > 0.0 ? (double)transfer_bytes / dt : 0.0;
            }
        }
        (void)sink;

        /* 6. Local filesystem write/read throughput */
        int nprinted = snprintf(tmp_path, sizeof(tmp_path), "%s/harmony_audit_io_XXXXXX", fs_dir);
        if (nprinted < 0 || (size_t)nprinted >= sizeof(tmp_path)) {
            tmp_path[0] = '\0';
            set_probe_error(res, "Filesystem temp path too long");
            goto cleanup;
        }
        tmp_fd = mkstemp(tmp_path);
        if (tmp_fd < 0) {
            tmp_path[0] = '\0';
            set_probe_error(res, "mkstemp failed under fs_dir");
            goto cleanup;
        }
        for (int i = 0; i < total; ++i) {
            if (lseek(tmp_fd, 0, SEEK_SET) < 0) {
                set_probe_error(res, "lseek(write) failed");
                goto cleanup;
            }
            double t0 = now_s();
            if (write_all(tmp_fd, host_src, fs_bytes) != 0 || fsync(tmp_fd) != 0) {
                set_probe_error(res, "local FS write/fsync failed");
                goto cleanup;
            }
            double dt = now_s() - t0;
            if (i >= warmup) {
                res->fs_write[i - warmup] = dt > 0.0 ? (double)fs_bytes / dt : 0.0;
            }

            if (lseek(tmp_fd, 0, SEEK_SET) < 0) {
                set_probe_error(res, "lseek(read) failed");
                goto cleanup;
            }
            t0 = now_s();
            if (read_all(tmp_fd, host_dst, fs_bytes) != 0) {
                set_probe_error(res, "local FS read failed");
                goto cleanup;
            }
            dt = now_s() - t0;
            if (i >= warmup) {
                res->fs_read[i - warmup] = dt > 0.0 ? (double)fs_bytes / dt : 0.0;
            }
        }
    }

    res->ok = 1;

cleanup:
    if (tmp_fd >= 0) close(tmp_fd);
    if (tmp_path[0] != '\0') unlink(tmp_path);
    if (queue && pinned_buf && pinned_ptr) {
        clEnqueueUnmapMemObject(queue, pinned_buf, pinned_ptr, 0, NULL, NULL);
        clFinish(queue);
    }
    if (pinned_buf) clReleaseMemObject(pinned_buf);
    if (dev_buf) clReleaseMemObject(dev_buf);
    if (out_flag) clReleaseMemObject(out_flag);
    if (kernel) clReleaseKernel(kernel);
    if (prog) clReleaseProgram(prog);
    if (queue) clReleaseCommandQueue(queue);
    if (ctx) clReleaseContext(ctx);
    free(host_src);
    free(host_dst);
}

static void print_probe_meta(const char *indent, const DeviceProbeResult *res,
                             const ProbeConfig *cfg, const char *target_device_type) {
    printf("%s\"meta\": {\n", indent);
    printf("%s  \"warmup\": %d,\n", indent, cfg->warmup);
    printf("%s  \"repetitions\": %d,\n", indent, cfg->reps);
    printf("%s  \"transfer_bytes\": %zu,\n", indent, cfg->transfer_bytes);
    if (res->include_host_and_fs) {
        printf("%s  \"fs_bytes\": %zu,\n", indent, cfg->fs_bytes);
        printf("%s  \"fs_dir\": ", indent); json_escape(cfg->fs_dir, stdout); fputs(",\n", stdout);
    }
    printf("%s  \"launch_iters\": %d,\n", indent, cfg->launch_iters);
    printf("%s  \"target_device_type\": ", indent); json_escape(target_device_type, stdout); fputs(",\n", stdout);
    printf("%s  \"opencl_stack\": ", indent); json_escape(res->plat_name, stdout); fputs(",\n", stdout);
    printf("%s  \"platform_version\": ", indent); json_escape(res->plat_ver, stdout); fputs(",\n", stdout);
    printf("%s  \"device_name\": ", indent); json_escape(res->dev_name, stdout); fputs(",\n", stdout);
    printf("%s  \"device_type\": \"%s\",\n", indent, res->is_gpu ? "GPU" : "CPU");
    printf("%s  \"probe\": \"builtin:colab/opencl_microbench.c\"\n", indent);
    printf("%s},\n", indent);
}

int main(int argc, char **argv) {
    int warmup = 2;
    int reps = 7;
    int launch_iters = 100;
    size_t transfer_bytes = 16u * 1024u * 1024u;
    size_t fs_bytes = 16u * 1024u * 1024u;
    const char *fs_dir = "/tmp";
    const char *device_type = "all";

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            if (parse_int_arg(argv[++i], 0, &warmup) != 0) {
                emit_fatal("Invalid --warmup value");
                return 0;
            }
        } else if (strcmp(argv[i], "--repetitions") == 0 && i + 1 < argc) {
            if (parse_int_arg(argv[++i], 1, &reps) != 0) {
                emit_fatal("Invalid --repetitions value");
                return 0;
            }
        } else if (strcmp(argv[i], "--launch-iters") == 0 && i + 1 < argc) {
            if (parse_int_arg(argv[++i], 1, &launch_iters) != 0) {
                emit_fatal("Invalid --launch-iters value");
                return 0;
            }
        } else if (strcmp(argv[i], "--transfer-bytes") == 0 && i + 1 < argc) {
            if (parse_size_arg(argv[++i], 1024u, &transfer_bytes) != 0) {
                emit_fatal("Invalid --transfer-bytes value");
                return 0;
            }
        } else if (strcmp(argv[i], "--fs-bytes") == 0 && i + 1 < argc) {
            if (parse_size_arg(argv[++i], 1024u, &fs_bytes) != 0) {
                emit_fatal("Invalid --fs-bytes value");
                return 0;
            }
        } else if (strcmp(argv[i], "--fs-dir") == 0 && i + 1 < argc) {
            fs_dir = argv[++i];
        } else if (strcmp(argv[i], "--device-type") == 0 && i + 1 < argc) {
            device_type = argv[++i];
            if (strcasecmp(device_type, "gpu") != 0 &&
                strcasecmp(device_type, "cpu") != 0 &&
                strcasecmp(device_type, "all") != 0) {
                emit_fatal("Invalid --device-type value (must be gpu, cpu, or all)");
                return 0;
            }
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            fprintf(stderr,
                    "Usage: %s [--warmup N] [--repetitions N] [--transfer-bytes B] "
                    "[--launch-iters N] [--fs-bytes B] [--fs-dir PATH] [--device-type gpu|cpu|all]\n",
                    argv[0]);
            return 0;
        } else {
            emit_fatal("Unknown CLI argument");
            return 0;
        }
    }

    cl_uint num_platforms = 0;
    if (clGetPlatformIDs(0, NULL, &num_platforms) != CL_SUCCESS || num_platforms == 0) {
        emit_fatal("No OpenCL platform/device found");
        return 0;
    }
    cl_platform_id *platforms = (cl_platform_id *)calloc(num_platforms, sizeof(cl_platform_id));
    if (!platforms || clGetPlatformIDs(num_platforms, platforms, NULL) != CL_SUCCESS) {
        free(platforms);
        emit_fatal("No OpenCL platform/device found");
        return 0;
    }

    int want_gpu = (strcasecmp(device_type, "all") == 0 || strcasecmp(device_type, "gpu") == 0);
    int want_cpu = (strcasecmp(device_type, "all") == 0 || strcasecmp(device_type, "cpu") == 0);

    cl_platform_id gpu_plat = NULL, cpu_plat = NULL, any_plat = NULL;
    cl_device_id gpu_dev = NULL, cpu_dev = NULL, any_dev = NULL;
    int gpu_is_gpu = 1, cpu_is_gpu = 0, any_is_gpu = 0;

    int found_gpu = want_gpu ? find_device_by_type(platforms, num_platforms, CL_DEVICE_TYPE_GPU, &gpu_plat, &gpu_dev, &gpu_is_gpu) : 0;
    int found_cpu = want_cpu ? find_device_by_type(platforms, num_platforms, CL_DEVICE_TYPE_CPU, &cpu_plat, &cpu_dev, &cpu_is_gpu) : 0;
    if (!found_gpu && !found_cpu && strcasecmp(device_type, "all") == 0) {
        (void)find_device_by_type(platforms, num_platforms, CL_DEVICE_TYPE_ALL, &any_plat, &any_dev, &any_is_gpu);
    }
    free(platforms);

    cl_platform_id prim_plat = found_gpu ? gpu_plat : (found_cpu ? cpu_plat : any_plat);
    cl_device_id prim_dev = found_gpu ? gpu_dev : (found_cpu ? cpu_dev : any_dev);
    int prim_is_gpu = found_gpu ? gpu_is_gpu : (found_cpu ? cpu_is_gpu : any_is_gpu);
    if (!prim_dev) {
        emit_fatal("No OpenCL platform/device found");
        return 0;
    }

    const ProbeConfig cfg = {
        warmup,
        reps,
        launch_iters,
        transfer_bytes,
        fs_bytes,
        fs_dir,
    };

    DeviceProbeResult primary;
    run_device_probe(prim_plat, prim_dev, prim_is_gpu, 1, &cfg, &primary);
    if (!primary.ok) {
        emit_fatal(primary.error_msg);
        free_probe_result(&primary);
        return 0;
    }

    DeviceProbeResult cpu_res;
    memset(&cpu_res, 0, sizeof(cpu_res));
    int ran_secondary_cpu = 0;
    const char *cpu_skip_reason = NULL;
    if (found_gpu && found_cpu && strcasecmp(device_type, "all") == 0) {
        ran_secondary_cpu = 1;
        run_device_probe(cpu_plat, cpu_dev, 0, 0, &cfg, &cpu_res);
    } else if (!found_cpu && strcasecmp(device_type, "all") == 0) {
        cpu_skip_reason = "no OpenCL CPU device detected";
    } else if (strcasecmp(device_type, "gpu") == 0) {
        cpu_skip_reason = "CPU probe skipped (--device-type gpu)";
    }

    /* Emit backward-compatible top-level GPU/primary JSON plus nested "cpu" block. */
    puts("{");
    print_probe_meta("  ", &primary, &cfg, device_type);
    print_samples_entry("  ", "h2d_common_bytes_per_s", "bytes_per_s", primary.h2d_common, reps, 1);
    print_samples_entry("  ", "d2h_common_bytes_per_s", "bytes_per_s", primary.d2h_common, reps, 1);
    print_samples_entry("  ", "h2d_pinned_bytes_per_s", "bytes_per_s", primary.h2d_pinned, reps, 1);
    print_samples_entry("  ", "d2h_pinned_bytes_per_s", "bytes_per_s", primary.d2h_pinned, reps, 1);
    print_samples_entry("  ", "kernel_launch_us", "us", primary.k_launch, reps, 1);
    print_samples_entry("  ", "kernel_sync_us", "us", primary.k_sync, reps, 1);
    print_samples_entry("  ", "host_memcpy_bytes_per_s", "bytes_per_s", primary.host_mc, reps, 1);
    print_samples_entry("  ", "local_fs_write_bytes_per_s", "bytes_per_s", primary.fs_write, reps, 1);
    print_samples_entry("  ", "local_fs_read_bytes_per_s", "bytes_per_s", primary.fs_read, reps, 1);
    if (ran_secondary_cpu && cpu_res.ok) {
        puts("  \"cpu\": {");
        puts("    \"available\": true,");
        print_probe_meta("    ", &cpu_res, &cfg, "cpu");
        print_samples_entry("    ", "h2d_common_bytes_per_s", "bytes_per_s", cpu_res.h2d_common, reps, 1);
        print_samples_entry("    ", "d2h_common_bytes_per_s", "bytes_per_s", cpu_res.d2h_common, reps, 1);
        print_samples_entry("    ", "h2d_pinned_bytes_per_s", "bytes_per_s", cpu_res.h2d_pinned, reps, 1);
        print_samples_entry("    ", "d2h_pinned_bytes_per_s", "bytes_per_s", cpu_res.d2h_pinned, reps, 1);
        print_samples_entry("    ", "kernel_launch_us", "us", cpu_res.k_launch, reps, 1);
        print_samples_entry("    ", "kernel_sync_us", "us", cpu_res.k_sync, reps, 0);
        puts("  }");
    } else if (ran_secondary_cpu && !cpu_res.ok) {
        fputs("  \"cpu\": {\"available\": false, \"reason\": ", stdout);
        json_escape(cpu_res.error_msg, stdout);
        puts("}");
    } else if (cpu_skip_reason) {
        fputs("  \"cpu\": {\"available\": false, \"reason\": ", stdout);
        json_escape(cpu_skip_reason, stdout);
        puts("}");
    } else {
        puts("  \"cpu\": {\"available\": true, \"primary\": true}");
    }
    puts("}");

    free_probe_result(&cpu_res);
    free_probe_result(&primary);
    return 0;
}
