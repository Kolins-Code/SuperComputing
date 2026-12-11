#include <iostream>
#include <cmath>
#include <cstdlib>
#include <mpi.h>
#include <omp.h>

double *sin_x;
double *sin_y;
double *sin_z;
double *cos_t;
double step_x, step_y, step_z, step_t;
double Lx, Ly, Lz, T;

void calculate_true_solution(int N,
                             int N_x_start, int N_x, 
                             int N_y_start, int N_y, 
                             int N_z_start, int N_z, 
                             int K)
{
    #pragma omp parallel
    {
    #pragma omp for
    for (int i = 0; i < N_x + 2; i++)
    {
       sin_x[i] = std::sin(2 * M_PI * ((N + N_x_start + i - 1) % N) * step_x / Lx); 
    }
    #pragma omp for
    for (int i = 0; i < N_y + 2; i++)
    {
       sin_y[i] = std::sin(4 * M_PI * ((N + N_y_start + i - 1) % N) * step_y / Ly); 
    }
    #pragma omp for
    for (int i = 0; i < N_z + 2; i++)
    {
       sin_z[i] = std::sin(6 * M_PI * ((N + N_z_start + i - 1) % N) * step_z / Lz); 
    }

    double a_t = M_PI * std::sqrt(4 / (Lx * Lx) + 16 / (Ly * Ly) + 36 / (Lz * Lz));
    #pragma omp for
    for (int i = 0; i < K; i++)
    {
        cos_t[i] = std::cos(a_t * step_t * i);
    }
    }
}

double true_solution(int x, int y, int z, int t)
{
    return sin_x[x] * sin_y[y] * sin_z[z] * cos_t[t];
}


int main(int argc, char* argv[])
{
    MPI_Init(&argc, &argv);

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    int process_num;
    MPI_Comm_rank(MPI_COMM_WORLD, &process_num);

    int N, K, ATTEMPTS;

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
        //N++;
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

    sin_x = (double*) malloc(N_x_galo * sizeof(double));
    sin_y = (double*) malloc(N_y_galo * sizeof(double));
    sin_z = (double*) malloc(N_z_galo * sizeof(double));
    cos_t = (double*) malloc(K * sizeof(double));

    int N2 = N_x_galo * N_y_galo;
    int N3 = N2 * N_z_galo;

    double *grid = (double*) malloc(N_x_galo * N_y_galo * N_z_galo * 3 * sizeof(double));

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

    for (int attempt = 0; attempt < ATTEMPTS; attempt++)
    {
        calculate_true_solution(N, N_x_start, N_x, N_y_start, N_y, N_z_start, N_z, K);
        double error = 0;

        #pragma omp parallel
        {
        #pragma omp for 
        for (int i = 0; i < N_z_galo; i++)
        {
            for (int j = 0; j < N_y_galo; j++)
            {
                for (int k = 0; k < N_x_galo; k++)
                {
                    grid[i * N2 + j * N_x_galo + k] = true_solution(k, j, i, 0);
                }
            }
        }

        #pragma omp for 
        for (int i = 1; i <= N_z; i++)
        {
            for (int j = 1; j <= N_y; j++)
            {
                for (int k = 1; k <= N_x; k++)
                {
                    
                        int central_index = i * N2 + j * N_x_galo + k;

                        grid[central_index + N3] = grid[central_index] + step_t * step_t / 2 * (
                                                (grid[central_index - 1] - 2 * grid[central_index] + grid[central_index + 1]) / (step_x * step_x) 
                                                + (grid[central_index - N_x_galo] - 2 * grid[central_index] + grid[central_index + N_x_galo]) / (step_y * step_y) 
                                                + (grid[central_index - N2] - 2 * grid[central_index] + grid[central_index + N2]) / (step_z * step_z));
                    
                }
            }
        }
        #pragma omp for reduction(max:error) 
        for (int i = 1; i <= N_z; i++)
        {
            for (int j = 1; j <= N_y; j++)
            {
                for (int k = 1; k <= N_x; k++)
                {
                    error = std::max(error, std::abs(grid[N3 + i * N2 + j * N_x_galo + k] - true_solution(k, j, i, 1)));
                }
            }
        }
        }

        for (int t = 2; t < K; t++)
        {
            int curr_t = t % 3;
            int prev_t = (curr_t == 0) ? 2: curr_t - 1;
            int prev_prev_t = (prev_t == 0) ? 2: prev_t - 1;

            MPI_Request requests[12];
            int time_index = prev_t * N3;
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

            #pragma omp parallel
            {
            #pragma omp for 
            for (int i = 2; i < N_z; i++)
            {
                for (int j = 2; j < N_y; j++)
                {
                    for (int k = 2; k < N_x; k++)
                    {
                        int central_index = time_index + i * N2 + j * N_x_galo + k;

                        grid[curr_t * N3 + i * N2 + j * N_x_galo + k] = 2 * grid[central_index] 
                                                - grid[prev_prev_t * N3 + i * N2 + j * N_x_galo + k] + step_t * step_t * (
                                                (grid[central_index - 1] - 2 * grid[central_index] 
                                                + grid[central_index + 1]) / (step_x * step_x) 
                                                + (grid[central_index - N_x_galo] - 2 * grid[central_index] 
                                                + grid[central_index + N_x_galo]) / (step_y * step_y) 
                                                + (grid[central_index - N2] - 2 * grid[central_index] 
                                                + grid[central_index + N2]) / (step_z * step_z));
                    }
                }
            }
            }

            MPI_Waitall(12, requests, MPI_STATUSES_IGNORE);

            #pragma omp parallel
            {
            #pragma omp for 
            for (int i = 1; i <= N_z; i++)
            {
                for (int j = 1; j <= N_y; j++)
                {
                    for (int k = 1; k <= N_x; k++)
                    {
                        if (k == 1 || k == N_x || j == 1 || j == N_y || i == 1 || i == N_z)   
                        {
                            int central_index = time_index + i * N2 + j * N_x_galo + k;

                            grid[curr_t * N3 + i * N2 + j * N_x_galo + k] = 2 * grid[central_index] 
                                                    - grid[prev_prev_t * N3 + i * N2 + j * N_x_galo + k] + step_t * step_t * (
                                                    (grid[central_index - 1] - 2 * grid[central_index] 
                                                    + grid[central_index + 1]) / (step_x * step_x) 
                                                    + (grid[central_index - N_x_galo] - 2 * grid[central_index] 
                                                    + grid[central_index + N_x_galo]) / (step_y * step_y) 
                                                    + (grid[central_index - N2] - 2 * grid[central_index] 
                                                    + grid[central_index + N2]) / (step_z * step_z));
                        }
                    }
                }
            }
            #pragma omp for reduction(max:error)
            for (int i = 1; i <= N_z; i++)
            {
                for (int j = 1; j <= N_y; j++)
                {
                    for (int k = 1; k <= N_x; k++)
                    {
                        error = std::max(error, std::abs(grid[curr_t * N3 + i * N2 + j * N_x_galo + k] - true_solution(k, j, i, t)));
                    }
                }
            }
            }

        }
        double max_error = 0;
        MPI_Reduce(&error, &max_error, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (process_num == 0)
        {
            std::cout << "Максимальная погрешность запуска " << attempt + 1 << ": " << max_error << "\n";
        }
    }

    MPI_Comm_free(&grid_comm);

    double end = MPI_Wtime();
    double time = end - start;
    double max_time = 0;
    MPI_Reduce(&time, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    if (process_num == 0)
    {
        std::cout << "Усредненное время выполнения (сек): " << max_time / ATTEMPTS << "\n";
    }
    
    MPI_Finalize();
    return 0;
}