#include <iostream>
#include <cstdio>
#include <cmath>
#include <mpi.h>

#define ERROR_CHECK(call)  									        \
do {											                    \
	cudaError_t res = call;							                \
	if (res != cudaSuccess) {							            \
		fprintf(stderr, "ERROR in %s:%d. Message: %s\n",			\
				__FILE__, __LINE__, cudaGetErrorString(res));		\
		exit(0);								                    \
	}										                        \
} while(0)


__global__ void calculate_true_solution(double *sin_x,
                                        double *sin_y,
                                        double *sin_z,
                                        double *cos_t,
                                        double step_x,
                                        double step_y,
                                        double step_z,
                                        double step_t,
                                        double Lx, 
                                        double Ly, 
                                        double Lz, 
                                        double T,
                                        int N,
                                        int N_x_start, int N_x, 
                                        int N_y_start, int N_y, 
                                        int N_z_start, int N_z, 
                                        int K)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = index; i < N_x + 2; i += stride)
    {
        sin_x[i] = sin(2 * M_PI * ((N + N_x_start + i - 1) % N) * step_x / Lx); 
    }
    for (int i = index; i < N_y + 2; i += stride)
    {
        sin_y[i] = sin(4 * M_PI * ((N + N_y_start + i - 1) % N) * step_y / Ly); 
    }
    for (int i = index; i < N_z + 2; i += stride)
    {
        sin_z[i] = sin(6 * M_PI * ((N + N_z_start + i - 1) % N) * step_z / Lz); 
    }

    double a_t = M_PI * sqrt(4 / (Lx * Lx) + 16 / (Ly * Ly) + 36 / (Lz * Lz));
    for (int i = index; i < K; i += stride)
    {
        cos_t[i] = cos(a_t * step_t * i);
    }

}

__device__ double true_solution(double *sin_x,
                                double *sin_y,
                                double *sin_z,
                                double *cos_t,
                                int x, int y, int z, int t)
{
    return sin_x[x] * sin_y[y] * sin_z[z] * cos_t[t];
}

__global__ void first_layer(double *sin_x,
                            double *sin_y,
                            double *sin_z,
                            double *cos_t,
                            double* grid, int N_x, int N_y, int N_z)
{
    int index_x = blockIdx.x * blockDim.x + threadIdx.x;
    int stride_x = blockDim.x * gridDim.x;
    int index_y = blockIdx.y * blockDim.y + threadIdx.y;
    int stride_y = blockDim.y * gridDim.y;
    int index_z = blockIdx.z * blockDim.z + threadIdx.z;
    int stride_z = blockDim.z * gridDim.z;

    int N2 = N_x * N_y;

    for (int i = index_z; i < N_z; i += stride_z)
    {
        for (int j = index_y; j < N_y; j += stride_y)
        {
            for (int k = index_x; k < N_x; k += stride_x)
            {
                grid[i * N2 + j * N_x + k] = true_solution(sin_x, sin_y, sin_z, cos_t, k, j, i, 0);
            }
        }
    }
}

__global__ void second_layer(double step_x,
                            double step_y,
                            double step_z,
                            double step_t,
                            double* grid, int N_x, int N_y, int N_z)
{
    int index_x = blockIdx.x * blockDim.x + threadIdx.x;
    int stride_x = blockDim.x * gridDim.x;
    int index_y = blockIdx.y * blockDim.y + threadIdx.y;
    int stride_y = blockDim.y * gridDim.y;
    int index_z = blockIdx.z * blockDim.z + threadIdx.z;
    int stride_z = blockDim.z * gridDim.z;

    int N2 = (N_x + 2) * (N_y + 2);
    int N3 = N2 * (N_z + 2);
    int N_x_galo = N_x + 2;

    for (int i = index_z + 1; i <= N_z; i += stride_z)
    {
        for (int j = index_y + 1; j <= N_y; j += stride_y)
        {
            for (int k = index_x + 1; k <= N_x; k += stride_x)
            {
                int central_index = i * N2 + j * N_x_galo + k;

                grid[central_index + N3] = grid[central_index] + step_t * step_t / 2 * (
                                        (grid[central_index - 1] - 2 * grid[central_index] + grid[central_index + 1]) / (step_x * step_x) 
                                        + (grid[central_index - N_x_galo] - 2 * grid[central_index] + grid[central_index + N_x_galo]) / (step_y * step_y) 
                                        + (grid[central_index - N2] - 2 * grid[central_index] + grid[central_index + N2]) / (step_z * step_z));
            }
        }
    }
}

__device__ double equation(double step_x,
                            double step_y,
                            double step_z,
                            double step_t,
                            double* grid,
                            int N_x_galo, int N2, int N3,
                            int i, int j, int k, int time_index, int prev_prev_t)
{
    int central_index = time_index + i * N2 + j * N_x_galo + k;

    return 2 * grid[central_index] 
                            - grid[prev_prev_t * N3 + i * N2 + j * N_x_galo + k] + step_t * step_t * (
                            (grid[central_index - 1] - 2 * grid[central_index] 
                            + grid[central_index + 1]) / (step_x * step_x) 
                            + (grid[central_index - N_x_galo] - 2 * grid[central_index] 
                            + grid[central_index + N_x_galo]) / (step_y * step_y) 
                            + (grid[central_index - N2] - 2 * grid[central_index] 
                            + grid[central_index + N2]) / (step_z * step_z));
}

__global__ void any_layer(double step_x,
                            double step_y,
                            double step_z,
                            double step_t,
                            int curr_t,
                            int time_index,
                            int prev_prev_t,
                            double* grid, int N_x, int N_y, int N_z)
{
    int index_x = blockIdx.x * blockDim.x + threadIdx.x;
    int stride_x = blockDim.x * gridDim.x;
    int index_y = blockIdx.y * blockDim.y + threadIdx.y;
    int stride_y = blockDim.y * gridDim.y;
    int index_z = blockIdx.z * blockDim.z + threadIdx.z;
    int stride_z = blockDim.z * gridDim.z;

    int N2 = (N_x + 2) * (N_y + 2);
    int N3 = N2 * (N_z + 2);
    int N_x_galo = N_x + 2;

    for (int i = index_z + 1; i <= N_z; i += stride_z)
    {
        for (int j = index_y + 1; j <= N_y; j += stride_y)
        {
            for (int k = index_x + 1; k <= N_x; k += stride_x)
            {

                grid[curr_t * N3 + i * N2 + j * N_x_galo + k] = equation(step_x,
                                                                         step_y,
                                                                         step_z,
                                                                         step_t,
                                                                         grid,
                                                                         N_x_galo, N2, N3,
                                                                         i, j, k, time_index, prev_prev_t);
            }
        }
    }
}

__global__ void calculate_error(double *sin_x,
                                double *sin_y,
                                double *sin_z,
                                double *cos_t,
                                double *error,
                                int curr_t, int t, double* grid, int N_x, int N_y, int N_z)
{
    int index_x = blockIdx.x * blockDim.x + threadIdx.x;
    int stride_x = blockDim.x * gridDim.x;
    int index_y = blockIdx.y * blockDim.y + threadIdx.y;
    int stride_y = blockDim.y * gridDim.y;
    int index_z = blockIdx.z * blockDim.z + threadIdx.z;
    int stride_z = blockDim.z * gridDim.z;

    int N2 = (N_x + 2) * (N_y + 2);
    int N3 = N2 * (N_z + 2);
    int N_x_galo = N_x + 2;

    for (int i = index_z + 1; i <= N_z; i += stride_z)
    {
        for (int j = index_y + 1; j <= N_y; j += stride_y)
        {
            for (int k = index_x + 1; k <= N_x; k += stride_x)
            {
                error[(i - 1) * N_x * N_y + (j - 1) * N_x + k - 1] = fabs(grid[curr_t * N3 + i * N2 + j * N_x_galo + k] 
                                                 - true_solution(sin_x, sin_y, sin_z, cos_t, k, j, i, t));
            }
        }
    }
}

__global__ void max_step(double *error, int n)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = index; i <n - (n + 1) / 2; i += stride)
    {
        error[i] = fmax(error[i], error[i + (n + 1) / 2]);
    }
}

static inline void copy_plane(double* destination, double* source, cudaMemcpyKind move_type,
                           int i_start, int j_start, int k_start, int i_size, int j_size, int k_size,
                           int whole_size_x, int whole_size_y)
{
    cudaMemcpy3DParms params;
    memset(&params, 0, sizeof(params));
    params.srcPtr = make_cudaPitchedPtr(source, (size_t)whole_size_x * sizeof(double),
                                        (size_t)whole_size_x * sizeof(double),  whole_size_y);
    params.dstPtr = make_cudaPitchedPtr(destination, (size_t)whole_size_x * sizeof(double),
                                        (size_t)whole_size_x * sizeof(double),  whole_size_y);
    params.srcPos = make_cudaPos((size_t)k_start * sizeof(double), j_start, i_start); 
    params.dstPos = make_cudaPos((size_t)k_start * sizeof(double), j_start, i_start);
    params.extent = make_cudaExtent((size_t)k_size * sizeof(double), j_size, i_size);
    params.kind = move_type;
    cudaMemcpy3D(&params);
}

int main(int argc, char* argv[])
{
    MPI_Init(&argc, &argv);

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    int process_num;
    MPI_Comm_rank(MPI_COMM_WORLD, &process_num);

    int N, K, ATTEMPTS;
    double step_x, step_y, step_z, step_t;
    double Lx, Ly, Lz, T;

    int double_sizes, int_sizes;
    MPI_Pack_size(4, MPI_DOUBLE, MPI_COMM_WORLD, &double_sizes);
    MPI_Pack_size(3, MPI_INT, MPI_COMM_WORLD, &int_sizes);
    int total_size = double_sizes + int_sizes;

    void *info_buffer = malloc(total_size);
    int position = 0;

    if (process_num == 0)
    {
        if (argc < 8)
            return 1;
        Lx = atof(argv[1]);
        Ly = atof(argv[2]);
        Lz = atof(argv[3]);
        T = atof(argv[4]);
        N = atoi(argv[5]);
        
        K = atoi(argv[6]);
        ATTEMPTS = atoi(argv[7]);

        MPI_Pack(&Lx, 1, MPI_DOUBLE, info_buffer, total_size, &position, MPI_COMM_WORLD);
        MPI_Pack(&Ly, 1, MPI_DOUBLE, info_buffer, total_size, &position, MPI_COMM_WORLD);
        MPI_Pack(&Lz, 1, MPI_DOUBLE, info_buffer, total_size, &position, MPI_COMM_WORLD);
        MPI_Pack(&T, 1, MPI_DOUBLE, info_buffer, total_size, &position, MPI_COMM_WORLD);
        MPI_Pack(&N, 1, MPI_INT, info_buffer, total_size, &position, MPI_COMM_WORLD);
        MPI_Pack(&K, 1, MPI_INT, info_buffer, total_size, &position, MPI_COMM_WORLD);
        MPI_Pack(&ATTEMPTS, 1, MPI_INT, info_buffer, total_size, &position, MPI_COMM_WORLD);
    }

    MPI_Bcast(info_buffer, total_size, MPI_PACKED, 0, MPI_COMM_WORLD);
    
    if (process_num != 0)
    {
        position = 0;
        MPI_Unpack(info_buffer, total_size, &position, &Lx,  1, MPI_DOUBLE, MPI_COMM_WORLD);
        MPI_Unpack(info_buffer, total_size, &position, &Ly,  1, MPI_DOUBLE, MPI_COMM_WORLD);
        MPI_Unpack(info_buffer, total_size, &position, &Lz,  1, MPI_DOUBLE, MPI_COMM_WORLD);
        MPI_Unpack(info_buffer, total_size, &position, &T,  1, MPI_DOUBLE, MPI_COMM_WORLD);
        MPI_Unpack(info_buffer, total_size, &position, &N,  1, MPI_INT, MPI_COMM_WORLD);
        MPI_Unpack(info_buffer, total_size, &position, &K,  1, MPI_INT, MPI_COMM_WORLD);
        MPI_Unpack(info_buffer, total_size, &position, &ATTEMPTS,  1, MPI_INT, MPI_COMM_WORLD);
    }

    int dims_num = 3;
    int dims[3] = {0, 0, 0};
    int periods[3] = {1, 1, 1};

    int process_amount;
    MPI_Comm_size(MPI_COMM_WORLD, &process_amount);

    MPI_Dims_create(process_amount, dims_num, dims);

    MPI_Comm grid_comm;
    MPI_Cart_create(MPI_COMM_WORLD, dims_num, dims, periods, 1, &grid_comm);

    int process_coords[dims_num];
    MPI_Comm_rank(grid_comm, &process_num);
    MPI_Cart_coords(grid_comm, process_num, dims_num, process_coords);

    step_x = Lx / N;
    step_y = Ly / N;
    step_z = Lz / N;
    step_t = T / (K - 1);

    int N_x = N / dims[0] + ((process_coords[0] < N % dims[0]) ? 1: 0);
    int N_y = N / dims[1] + ((process_coords[1] < N % dims[1]) ? 1: 0);
    int N_z = N / dims[2] + ((process_coords[2] < N % dims[2]) ? 1: 0);

    int N_x_galo = N_x + 2;
    int N_y_galo = N_y + 2;
    int N_z_galo = N_z + 2; 

    double *sin_x;
    double *sin_y;
    double *sin_z;
    double *cos_t;

    int device_count = 0;
    ERROR_CHECK(cudaGetDeviceCount(&device_count));
    int device = process_num % device_count;
    ERROR_CHECK(cudaSetDevice(device));
    ERROR_CHECK(cudaFree(0));

    ERROR_CHECK(cudaMalloc(&sin_x, sizeof(double) * N_x_galo));
    ERROR_CHECK(cudaMalloc(&sin_y, sizeof(double) * N_y_galo));
    ERROR_CHECK(cudaMalloc(&sin_z, sizeof(double) * N_z_galo));
    ERROR_CHECK(cudaMalloc(&cos_t, sizeof(double) * K));

    int N2 = N_x_galo * N_y_galo;
    int N3 = N2 * N_z_galo;

    double *grid = (double*) malloc(N_x_galo * N_y_galo * N_z_galo * 3 * sizeof(double));

    double *cuda_grid;
    ERROR_CHECK(cudaMalloc(&cuda_grid, N_x_galo * N_y_galo * N_z_galo * 3 * sizeof(double)));
    double *cuda_error;
    ERROR_CHECK(cudaMalloc(&cuda_error, N_x_galo * N_y_galo * N_z_galo * sizeof(double)));

    int N_x_start = (std::min(process_coords[0], N % dims[0])) * (N / dims[0] + 1) + (std::max(process_coords[0] - N % dims[0], 0)) * N / dims[0];
    int N_y_start = (std::min(process_coords[1], N % dims[1])) * (N / dims[1] + 1) + (std::max(process_coords[1] - N % dims[1], 0)) * N / dims[1];
    int N_z_start = (std::min(process_coords[2], N % dims[2])) * (N / dims[2] + 1) + (std::max(process_coords[2] - N % dims[2], 0)) * N / dims[2];

    MPI_Datatype edge_x;
    MPI_Datatype edge_y;
    MPI_Datatype edge_z;

    int galo_sizes[3] = {N_z_galo, N_y_galo, N_x_galo};
    int sizes_x[3] = {N_z, N_y, 1};
    int sizes_y[3] = {N_z, 1, N_x};
    int sizes_z[3] = {1, N_y, N_x};
    int shifts_x[3] = {1, 1, 0};
    int shifts_y[3] = {1, 0, 1};
    int shifts_z[3] = {0, 1, 1};

    MPI_Type_create_subarray(dims_num, galo_sizes, sizes_x, shifts_x, MPI_ORDER_C, MPI_DOUBLE, &edge_x);
    MPI_Type_create_subarray(dims_num, galo_sizes, sizes_y, shifts_y, MPI_ORDER_C, MPI_DOUBLE, &edge_y);
    MPI_Type_create_subarray(dims_num, galo_sizes, sizes_z, shifts_z, MPI_ORDER_C, MPI_DOUBLE, &edge_z);
    MPI_Type_commit(&edge_x);
    MPI_Type_commit(&edge_y);
    MPI_Type_commit(&edge_z);

    int left, right, up, down, forward, backward;
    MPI_Cart_shift(grid_comm, 0, 1, &left, &right);
    MPI_Cart_shift(grid_comm, 1, 1, &down, &up);
    MPI_Cart_shift(grid_comm, 2, 1, &backward, &forward);

    double end_init = MPI_Wtime();
    double init_time = end_init - start;

    double error_time = 0;
    double host_device_time = 0;
    double grid_time = 0;
    double true_solution_time = 0;
    double mpi_send_time = 0;
    for (int attempt = 0; attempt < ATTEMPTS; attempt++)
    {
        double true_solution_time_start = MPI_Wtime();
        calculate_true_solution<<<56, 1024>>>(sin_x, sin_y, sin_z, cos_t,
                                              step_x, step_y, step_z, step_t, 
                                              Lx, Ly, Lz, T,
                                              N, N_x_start, N_x, N_y_start, N_y, N_z_start, N_z, K);
        ERROR_CHECK(cudaGetLastError());
        ERROR_CHECK(cudaDeviceSynchronize());
        double true_solution_time_end = MPI_Wtime();
        true_solution_time += true_solution_time_end - true_solution_time_start;
    
        double grid_time_start = MPI_Wtime();
        first_layer<<<dim3(4, 4, 4), dim3(32, 16, 2)>>>(sin_x, sin_y, sin_z, cos_t,
                                                      cuda_grid, N_x_galo, N_y_galo, N_z_galo);
        ERROR_CHECK(cudaGetLastError());
        ERROR_CHECK(cudaDeviceSynchronize());

        double error = 0;

        second_layer<<<dim3(4, 4, 4), dim3(32, 16, 2)>>>(step_x, step_y, step_z, step_t,
                                                       cuda_grid, N_x, N_y, N_z);
        ERROR_CHECK(cudaGetLastError());
        ERROR_CHECK(cudaDeviceSynchronize());

        double grid_time_end = MPI_Wtime();
        grid_time += grid_time_end - grid_time_start;
        
        double error_time_start = MPI_Wtime();
        calculate_error<<<dim3(4, 4, 4), dim3(32, 16, 2)>>>(sin_x, sin_y, sin_z, cos_t, cuda_error, 1, 1,
                                                         cuda_grid, N_x, N_y, N_z);
        ERROR_CHECK(cudaGetLastError());
        ERROR_CHECK(cudaDeviceSynchronize());
        double error_time_end = MPI_Wtime();
        error_time += error_time_end - error_time_start;

        error_time_start = MPI_Wtime();
        int n = N3;
        while (n > 1) {
            max_step<<<56, 1024>>>(cuda_error, n);
            n = (n + 1)/ 2;
            ERROR_CHECK(cudaGetLastError());
            ERROR_CHECK(cudaDeviceSynchronize());
        }
        error_time_end = MPI_Wtime();
        error_time += error_time_end - error_time_start;

        double host_device_time_start = MPI_Wtime();
        ERROR_CHECK(cudaMemcpy(&error, cuda_error, sizeof(double), cudaMemcpyDeviceToHost));
        double host_device_time_end = MPI_Wtime();
        host_device_time += host_device_time_end - host_device_time_start;

        for (int t = 2; t < K; t++)
        {
            int curr_t = t % 3;
            int prev_t = (curr_t == 0) ? 2: curr_t - 1;
            int prev_prev_t = (prev_t == 0) ? 2: prev_t - 1;

            MPI_Request requests[12];
            int time_index = prev_t * N3;

            host_device_time_start = MPI_Wtime();
            copy_plane(grid + time_index, cuda_grid + time_index, cudaMemcpyDeviceToHost, 1, 1, 1, N_z, N_y, 1, N_x_galo, N_y_galo); 
            copy_plane(grid + time_index, cuda_grid + time_index, cudaMemcpyDeviceToHost, 1, 1, N_x, N_z, N_y, 1, N_x_galo, N_y_galo); 
            copy_plane(grid + time_index, cuda_grid + time_index, cudaMemcpyDeviceToHost, 1, 1, 1, N_z, 1, N_x, N_x_galo, N_y_galo); 
            copy_plane(grid + time_index, cuda_grid + time_index, cudaMemcpyDeviceToHost, 1, N_y, 1, N_z, 1, N_x, N_x_galo, N_y_galo); 
            copy_plane(grid + time_index, cuda_grid + time_index, cudaMemcpyDeviceToHost, 1, 1, 1, 1, N_y, N_x, N_x_galo, N_y_galo);
            copy_plane(grid + time_index, cuda_grid + time_index, cudaMemcpyDeviceToHost, N_z, 1, 1, 1, N_y, N_x, N_x_galo, N_y_galo);
            host_device_time_end = MPI_Wtime();
            host_device_time += host_device_time_end - host_device_time_start;

            double mpi_send_time_start = MPI_Wtime();

            MPI_Irecv(&grid[time_index], 1, edge_x, left, 0, grid_comm, &requests[0]);
            MPI_Irecv(&grid[time_index + N_x_galo - 1], 1, edge_x, right, 1, grid_comm, &requests[1]);
            MPI_Irecv(&grid[time_index], 1, edge_y, down, 2, grid_comm, &requests[2]);
            MPI_Irecv(&grid[time_index + (N_y_galo - 1) * N_x_galo], 1, edge_y, up, 3, grid_comm, &requests[3]);
            MPI_Irecv(&grid[time_index], 1, edge_z, backward, 4, grid_comm, &requests[4]);
            MPI_Irecv(&grid[time_index + (N_z_galo - 1) * N2], 1, edge_z, forward, 5, grid_comm, &requests[5]);

            MPI_Isend(&grid[time_index + 1], 1, edge_x, left, 1, grid_comm, &requests[6]);
            MPI_Isend(&grid[time_index + N_x], 1, edge_x, right, 0, grid_comm, &requests[7]);
            MPI_Isend(&grid[time_index + N_x_galo], 1, edge_y, down, 3, grid_comm, &requests[8]);
            MPI_Isend(&grid[time_index + N_y * N_x_galo], 1, edge_y, up, 2, grid_comm, &requests[9]);
            MPI_Isend(&grid[time_index + N2], 1, edge_z, backward, 5, grid_comm, &requests[10]);
            MPI_Isend(&grid[time_index + N_z * N2], 1, edge_z, forward, 4, grid_comm, &requests[11]);

            MPI_Waitall(12, requests, MPI_STATUSES_IGNORE);

            double mpi_send_time_end = MPI_Wtime();
            mpi_send_time += mpi_send_time_end - mpi_send_time_start;

            host_device_time_start = MPI_Wtime();
            copy_plane(cuda_grid + time_index, grid + time_index, cudaMemcpyHostToDevice, 1, 1, 0, N_z,N_y, 1, N_x_galo, N_y_galo); 
            copy_plane(cuda_grid + time_index, grid + time_index, cudaMemcpyHostToDevice, 1, 1, N_x_galo - 1, N_z, N_y, 1, N_x_galo, N_y_galo); 
            copy_plane(cuda_grid + time_index, grid + time_index, cudaMemcpyHostToDevice, 1, 0, 1, N_z, 1, N_x, N_x_galo, N_y_galo); 
            copy_plane(cuda_grid + time_index, grid + time_index, cudaMemcpyHostToDevice, 1, N_y_galo - 1,1, N_z, 1, N_x, N_x_galo, N_y_galo); 
            copy_plane(cuda_grid + time_index, grid + time_index, cudaMemcpyHostToDevice, 0, 1, 1, 1, N_y, N_x, N_x_galo, N_y_galo); 
            copy_plane(cuda_grid + time_index, grid + time_index, cudaMemcpyHostToDevice, N_z_galo - 1, 1, 1, 1, N_y, N_x, N_x_galo, N_y_galo);
            host_device_time_end = MPI_Wtime();
            host_device_time += host_device_time_end - host_device_time_start;

            grid_time_start = MPI_Wtime();
            any_layer<<<dim3(4, 4, 4), dim3(32, 16, 2)>>>(step_x, step_y, step_z, step_t,
                                                        curr_t, time_index, prev_prev_t,
                                                        cuda_grid, N_x, N_y, N_z);
            ERROR_CHECK(cudaGetLastError());
            ERROR_CHECK(cudaDeviceSynchronize());
            grid_time_end = MPI_Wtime();
            grid_time += grid_time_end - grid_time_start;
        
            error_time_start = MPI_Wtime();
            calculate_error<<<dim3(4, 4, 4), dim3(32, 16, 2)>>>(sin_x, sin_y, sin_z, cos_t, cuda_error, curr_t, t,
                                                         cuda_grid, N_x, N_y, N_z);
            ERROR_CHECK(cudaGetLastError());
            ERROR_CHECK(cudaDeviceSynchronize());
            error_time_end = MPI_Wtime();
            error_time += error_time_end - error_time_start;

            error_time_start = MPI_Wtime();
            int n = N_x * N_y * N_z;
            while (n > 1) {
                max_step<<<56, 1024>>>(cuda_error, n);
                n =  n / 2;
                ERROR_CHECK(cudaGetLastError());
                ERROR_CHECK(cudaDeviceSynchronize());
            }
            error_time_end = MPI_Wtime();
            error_time += error_time_end - error_time_start;

            double layer_error;
            host_device_time_start = MPI_Wtime();
            ERROR_CHECK(cudaMemcpy(&layer_error, cuda_error, sizeof(double), cudaMemcpyDeviceToHost));
            host_device_time_end = MPI_Wtime();
            host_device_time += host_device_time_end - host_device_time_start;
            error = std::max(layer_error, error);
        }
        double max_error = 0;
        MPI_Reduce(&error, &max_error, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (process_num == 0)
        {
            std::cout << "Максимальная погрешность запуска " << attempt + 1 << ": " << max_error << "\n";
        }
    }

    double destroy_time_start = MPI_Wtime();
    MPI_Comm_free(&grid_comm);
    ERROR_CHECK(cudaFree(sin_x));
    ERROR_CHECK(cudaFree(sin_y));
    ERROR_CHECK(cudaFree(sin_z));
    ERROR_CHECK(cudaFree(cos_t));
    ERROR_CHECK(cudaFree(cuda_grid));
    ERROR_CHECK(cudaFree(cuda_error));
    free(grid);
    double destroy_time_end = MPI_Wtime();
    double destroy_time = destroy_time_end - destroy_time_start;


    double end = MPI_Wtime();
    double time = end - start;
    double max_time = 0;
    double max_error_time = 0;
    double max_host_device_time = 0;
    double max_grid_time = 0;
    double max_true_solution_time = 0;
    double max_mpi_send_time = 0;
    MPI_Reduce(&time, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&error_time, &max_error_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&host_device_time, &max_host_device_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&grid_time, &max_grid_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&true_solution_time, &max_true_solution_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&mpi_send_time, &max_mpi_send_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (process_num == 0)
    {
        std::cout << "Усредненное время выполнения (сек): " << max_time / ATTEMPTS << "\n";

        std::cout << "Время инициализации (сек): " << init_time << "\n";
        std::cout << "Усредненное время выполнения циклов на сетке (сек): " << max_grid_time / ATTEMPTS << "\n";
        std::cout << "Усредненное время выполнения расчета ошибки (сек): " << max_error_time / ATTEMPTS << "\n";
        std::cout << "Усредненное время выполнения обменов host device и обратно (сек): " << max_host_device_time / ATTEMPTS << "\n";
        std::cout << "Усредненное время выполнения предрасчета точного решения (сек): " << max_true_solution_time / ATTEMPTS << "\n";
        std::cout << "Усредненное время выполнения основных обменов между mpi процессами (сек): " << max_mpi_send_time / ATTEMPTS << "\n";
        std::cout << "Время завершения (сек): " << destroy_time << "\n";
    }

    MPI_Finalize();
    return 0;
}