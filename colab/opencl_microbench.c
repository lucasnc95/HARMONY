/*
 * HARMONY Colab Pre-Cluster Validation: OpenCL-only session microbenchmark helper.
 *
 * Issue #36: measures H2D/D2H throughput (common malloc vs pinned
 * CL_MEM_ALLOC_HOST_PTR/mapped host memory), kernel launch/sync latency,
 * host memcpy throughput, and local filesystem write/read throughput on the
 * same OpenCL ICD/toolchain stack as the HARMONY workloads. No PyTorch/CUDA.
 *
 * Build:
 *   cc -O2 -Wall -Wextra -std=c11 -DCL_TARGET_OPENCL_VERSION=120 \
 *      colab/opencl_microbench.c -o opencl_microbench -lOpenCL
 *
 * Output: JSON object on stdout matching colab/session_audit.py MICROBENCH_KEYS.
 */

#define _POSIX_C_SOURCE 200809L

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

static void print_samples_entry(const char *key, const char *unit, const double *vals, int n, int trailing_comma) {
    printf("  \"%s\": {\"unit\": \"%s\", \"samples\": [", key, unit);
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

static int find_opencl_device(const char *target_type, cl_platform_id *out_plat, cl_device_id *out_dev, int *out_is_gpu) {
    cl_uint num_platforms = 0;
    cl_int err = clGetPlatformIDs(0, NULL, &num_platforms);
    if (err != CL_SUCCESS || num_platforms == 0) {
        return -1;
    }
    cl_platform_id *platforms = (cl_platform_id *)calloc(num_platforms, sizeof(cl_platform_id));
    if (!platforms) {
        return -1;
    }
    err = clGetPlatformIDs(num_platforms, platforms, NULL);
    if (err != CL_SUCCESS) {
        free(platforms);
        return -1;
    }

    int check_gpu = (!target_type || strcasecmp(target_type, "all") == 0 || strcasecmp(target_type, "gpu") == 0);
    int check_cpu = (!target_type || strcasecmp(target_type, "all") == 0 || strcasecmp(target_type, "cpu") == 0);

    int found = 0;
    if (check_gpu) {
        for (cl_uint i = 0; i < num_platforms && !found; ++i) {
            cl_device_id dev = NULL;
            if (clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, 1, &dev, NULL) == CL_SUCCESS && dev) {
                *out_plat = platforms[i];
                *out_dev = dev;
                *out_is_gpu = 1;
                found = 1;
            }
        }
    }
    if (!found && check_cpu) {
        for (cl_uint i = 0; i < num_platforms && !found; ++i) {
            cl_device_id dev = NULL;
            if (clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_CPU, 1, &dev, NULL) == CL_SUCCESS && dev) {
                *out_plat = platforms[i];
                *out_dev = dev;
                *out_is_gpu = 0;
                found = 1;
            }
        }
    }
    if (!found && (!target_type || strcasecmp(target_type, "all") == 0)) {
        for (cl_uint i = 0; i < num_platforms && !found; ++i) {
            cl_device_id dev = NULL;
            if (clGetDeviceIDs(platforms[i], CL_DEVICE_TYPE_ALL, 1, &dev, NULL) == CL_SUCCESS && dev) {
                *out_plat = platforms[i];
                *out_dev = dev;
                *out_is_gpu = 0;
                found = 1;
            }
        }
    }

    if (found) {
        cl_device_type dtype = 0;
        if (clGetDeviceInfo(*out_dev, CL_DEVICE_TYPE, sizeof(dtype), &dtype, NULL) == CL_SUCCESS) {
            *out_is_gpu = (dtype & CL_DEVICE_TYPE_GPU) ? 1 : 0;
        }
    }

    free(platforms);
    return found ? 0 : -1;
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

    int exit_code = 0;
    cl_platform_id plat = NULL;
    cl_device_id dev = NULL;
    int is_gpu = 0;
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
    double *h2d_common = NULL, *d2h_common = NULL;
    double *h2d_pinned = NULL, *d2h_pinned = NULL;
    double *k_launch = NULL, *k_sync = NULL;
    double *host_mc = NULL, *fs_write = NULL, *fs_read = NULL;
    char tmp_path[1024];
    tmp_path[0] = '\0';
    int tmp_fd = -1;
    char plat_name[256] = "unknown";
    char plat_ver[256] = "unknown";
    char dev_name[256] = "unknown";

    if (find_opencl_device(device_type, &plat, &dev, &is_gpu) != 0) {
        emit_fatal("No OpenCL platform/device found");
        goto cleanup;
    }

    clGetPlatformInfo(plat, CL_PLATFORM_NAME, sizeof(plat_name) - 1, plat_name, NULL);
    clGetPlatformInfo(plat, CL_PLATFORM_VERSION, sizeof(plat_ver) - 1, plat_ver, NULL);
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dev_name) - 1, dev_name, NULL);

    cl_int err = CL_SUCCESS;
    ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    if (!ctx || err != CL_SUCCESS) {
        emit_fatal("clCreateContext failed");
        goto cleanup;
    }
    queue = clCreateCommandQueue(ctx, dev, 0, &err);
    if (!queue || err != CL_SUCCESS) {
        emit_fatal("clCreateCommandQueue failed");
        goto cleanup;
    }

    size_t src_len = strlen(EMPTY_KERNEL_SRC);
    prog = clCreateProgramWithSource(ctx, 1, &EMPTY_KERNEL_SRC, &src_len, &err);
    if (!prog || err != CL_SUCCESS) {
        emit_fatal("clCreateProgramWithSource failed");
        goto cleanup;
    }
    err = clBuildProgram(prog, 1, &dev, NULL, NULL, NULL);
    if (err != CL_SUCCESS) {
        emit_fatal("clBuildProgram failed for noop kernel");
        goto cleanup;
    }
    kernel = clCreateKernel(prog, "harmony_noop", &err);
    if (!kernel || err != CL_SUCCESS) {
        emit_fatal("clCreateKernel failed");
        goto cleanup;
    }

    out_flag = clCreateBuffer(ctx, CL_MEM_READ_WRITE, sizeof(int), NULL, &err);
    if (!out_flag || err != CL_SUCCESS) {
        emit_fatal("clCreateBuffer(out_flag) failed");
        goto cleanup;
    }
    err = clSetKernelArg(kernel, 0, sizeof(cl_mem), &out_flag);
    if (err != CL_SUCCESS) {
        emit_fatal("clSetKernelArg failed");
        goto cleanup;
    }

    size_t max_buf = transfer_bytes > fs_bytes ? transfer_bytes : fs_bytes;
    host_src = (unsigned char *)malloc(max_buf);
    host_dst = (unsigned char *)malloc(max_buf);
    h2d_common = (double *)calloc((size_t)reps, sizeof(double));
    d2h_common = (double *)calloc((size_t)reps, sizeof(double));
    h2d_pinned = (double *)calloc((size_t)reps, sizeof(double));
    d2h_pinned = (double *)calloc((size_t)reps, sizeof(double));
    k_launch = (double *)calloc((size_t)reps, sizeof(double));
    k_sync = (double *)calloc((size_t)reps, sizeof(double));
    host_mc = (double *)calloc((size_t)reps, sizeof(double));
    fs_write = (double *)calloc((size_t)reps, sizeof(double));
    fs_read = (double *)calloc((size_t)reps, sizeof(double));
    if (!host_src || !host_dst || !h2d_common || !d2h_common || !h2d_pinned ||
        !d2h_pinned || !k_launch || !k_sync || !host_mc || !fs_write || !fs_read) {
        emit_fatal("Host allocation failed");
        goto cleanup;
    }
    memset(host_src, 0x5A, max_buf);
    memset(host_dst, 0x00, max_buf);

    dev_buf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, transfer_bytes, NULL, &err);
    if (!dev_buf || err != CL_SUCCESS) {
        emit_fatal("clCreateBuffer(dev_buf) failed");
        goto cleanup;
    }
    pinned_buf = clCreateBuffer(
        ctx, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, transfer_bytes, NULL, &err
    );
    if (!pinned_buf || err != CL_SUCCESS) {
        emit_fatal("clCreateBuffer(CL_MEM_ALLOC_HOST_PTR) failed");
        goto cleanup;
    }
    pinned_ptr = clEnqueueMapBuffer(
        queue, pinned_buf, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE,
        0, transfer_bytes, 0, NULL, NULL, &err
    );
    if (!pinned_ptr || err != CL_SUCCESS) {
        emit_fatal("clEnqueueMapBuffer failed");
        goto cleanup;
    }
    memcpy(pinned_ptr, host_src, transfer_bytes);

    int total = warmup + reps;
    volatile unsigned char sink = 0;
    size_t gsize = 1;

    /* 1. H2D / D2H common malloc buffer */
    for (int i = 0; i < total; ++i) {
        double t0 = now_s();
        err = clEnqueueWriteBuffer(queue, dev_buf, CL_TRUE, 0, transfer_bytes, host_src, 0, NULL, NULL);
        double dt = now_s() - t0;
        if (err != CL_SUCCESS) {
            emit_fatal("clEnqueueWriteBuffer(common) failed");
            goto cleanup;
        }
        if (i >= warmup) {
            h2d_common[i - warmup] = dt > 0.0 ? (double)transfer_bytes / dt : 0.0;
        }

        t0 = now_s();
        err = clEnqueueReadBuffer(queue, dev_buf, CL_TRUE, 0, transfer_bytes, host_dst, 0, NULL, NULL);
        dt = now_s() - t0;
        if (err != CL_SUCCESS) {
            emit_fatal("clEnqueueReadBuffer(common) failed");
            goto cleanup;
        }
        if (i >= warmup) {
            d2h_common[i - warmup] = dt > 0.0 ? (double)transfer_bytes / dt : 0.0;
        }
    }

    /* 2. H2D / D2H pinned (CL_MEM_ALLOC_HOST_PTR mapped) buffer */
    for (int i = 0; i < total; ++i) {
        double t0 = now_s();
        err = clEnqueueWriteBuffer(queue, dev_buf, CL_TRUE, 0, transfer_bytes, pinned_ptr, 0, NULL, NULL);
        double dt = now_s() - t0;
        if (err != CL_SUCCESS) {
            emit_fatal("clEnqueueWriteBuffer(pinned) failed");
            goto cleanup;
        }
        if (i >= warmup) {
            h2d_pinned[i - warmup] = dt > 0.0 ? (double)transfer_bytes / dt : 0.0;
        }

        t0 = now_s();
        err = clEnqueueReadBuffer(queue, dev_buf, CL_TRUE, 0, transfer_bytes, pinned_ptr, 0, NULL, NULL);
        dt = now_s() - t0;
        if (err != CL_SUCCESS) {
            emit_fatal("clEnqueueReadBuffer(pinned) failed");
            goto cleanup;
        }
        if (i >= warmup) {
            d2h_pinned[i - warmup] = dt > 0.0 ? (double)transfer_bytes / dt : 0.0;
        }
    }

    /* 3. Kernel launch throughput (batched enqueue + single clFinish) */
    for (int i = 0; i < total; ++i) {
        double t0 = now_s();
        for (int k = 0; k < launch_iters; ++k) {
            err = clEnqueueNDRangeKernel(queue, kernel, 1, NULL, &gsize, NULL, 0, NULL, NULL);
            if (err != CL_SUCCESS) {
                emit_fatal("clEnqueueNDRangeKernel(launch) failed");
                goto cleanup;
            }
        }
        err = clFinish(queue);
        double dt = now_s() - t0;
        if (err != CL_SUCCESS) {
            emit_fatal("clFinish(launch) failed");
            goto cleanup;
        }
        if (i >= warmup) {
            k_launch[i - warmup] = (dt * 1e6) / (double)launch_iters;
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
            emit_fatal("clEnqueueNDRangeKernel/clFinish(sync) failed");
            goto cleanup;
        }
        if (i >= warmup) {
            k_sync[i - warmup] = dt * 1e6;
        }
    }

    /* 5. Host memcpy throughput */
    for (int i = 0; i < total; ++i) {
        double t0 = now_s();
        memcpy(host_dst, host_src, transfer_bytes);
        sink ^= host_dst[i % transfer_bytes];
        double dt = now_s() - t0;
        if (i >= warmup) {
            host_mc[i - warmup] = dt > 0.0 ? (double)transfer_bytes / dt : 0.0;
        }
    }
    (void)sink;

    /* 6. Local filesystem write/read throughput */
    int nprinted = snprintf(tmp_path, sizeof(tmp_path), "%s/harmony_audit_io_XXXXXX", fs_dir);
    if (nprinted < 0 || (size_t)nprinted >= sizeof(tmp_path)) {
        tmp_path[0] = '\0';
        emit_fatal("Filesystem temp path too long");
        goto cleanup;
    }
    tmp_fd = mkstemp(tmp_path);
    if (tmp_fd < 0) {
        tmp_path[0] = '\0';
        emit_fatal("mkstemp failed under fs_dir");
        goto cleanup;
    }
    for (int i = 0; i < total; ++i) {
        if (lseek(tmp_fd, 0, SEEK_SET) < 0) {
            emit_fatal("lseek(write) failed");
            goto cleanup;
        }
        double t0 = now_s();
        if (write_all(tmp_fd, host_src, fs_bytes) != 0 || fsync(tmp_fd) != 0) {
            emit_fatal("local FS write/fsync failed");
            goto cleanup;
        }
        double dt = now_s() - t0;
        if (i >= warmup) {
            fs_write[i - warmup] = dt > 0.0 ? (double)fs_bytes / dt : 0.0;
        }

        if (lseek(tmp_fd, 0, SEEK_SET) < 0) {
            emit_fatal("lseek(read) failed");
            goto cleanup;
        }
        t0 = now_s();
        if (read_all(tmp_fd, host_dst, fs_bytes) != 0) {
            emit_fatal("local FS read failed");
            goto cleanup;
        }
        dt = now_s() - t0;
        if (i >= warmup) {
            fs_read[i - warmup] = dt > 0.0 ? (double)fs_bytes / dt : 0.0;
        }
    }

    /* Emit structured JSON */
    puts("{");
    fputs("  \"meta\": {\n", stdout);
    printf("    \"warmup\": %d,\n", warmup);
    printf("    \"repetitions\": %d,\n", reps);
    printf("    \"transfer_bytes\": %zu,\n", transfer_bytes);
    printf("    \"fs_bytes\": %zu,\n", fs_bytes);
    printf("    \"launch_iters\": %d,\n", launch_iters);
    fputs("    \"fs_dir\": ", stdout); json_escape(fs_dir, stdout); fputs(",\n", stdout);
    fputs("    \"target_device_type\": ", stdout); json_escape(device_type, stdout); fputs(",\n", stdout);
    fputs("    \"opencl_stack\": ", stdout); json_escape(plat_name, stdout); fputs(",\n", stdout);
    fputs("    \"platform_version\": ", stdout); json_escape(plat_ver, stdout); fputs(",\n", stdout);
    fputs("    \"device_name\": ", stdout); json_escape(dev_name, stdout); fputs(",\n", stdout);
    printf("    \"device_type\": \"%s\",\n", is_gpu ? "GPU" : "CPU");
    fputs("    \"probe\": \"builtin:colab/opencl_microbench.c\"\n", stdout);
    fputs("  },\n", stdout);
    print_samples_entry("h2d_common_bytes_per_s", "bytes_per_s", h2d_common, reps, 1);
    print_samples_entry("d2h_common_bytes_per_s", "bytes_per_s", d2h_common, reps, 1);
    print_samples_entry("h2d_pinned_bytes_per_s", "bytes_per_s", h2d_pinned, reps, 1);
    print_samples_entry("d2h_pinned_bytes_per_s", "bytes_per_s", d2h_pinned, reps, 1);
    print_samples_entry("kernel_launch_us", "us", k_launch, reps, 1);
    print_samples_entry("kernel_sync_us", "us", k_sync, reps, 1);
    print_samples_entry("host_memcpy_bytes_per_s", "bytes_per_s", host_mc, reps, 1);
    print_samples_entry("local_fs_write_bytes_per_s", "bytes_per_s", fs_write, reps, 1);
    print_samples_entry("local_fs_read_bytes_per_s", "bytes_per_s", fs_read, reps, 0);
    puts("}");

cleanup:
    if (tmp_fd >= 0) {
        close(tmp_fd);
    }
    if (tmp_path[0] != '\0') {
        unlink(tmp_path);
    }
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
    free(h2d_common);
    free(d2h_common);
    free(h2d_pinned);
    free(d2h_pinned);
    free(k_launch);
    free(k_sync);
    free(host_mc);
    free(fs_write);
    free(fs_read);
    return exit_code;
}
