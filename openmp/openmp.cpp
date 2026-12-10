#include <iostream>
#include <cmath>
#include <omp.h>


int main(int argc, char* argv[])
{
    if (argc < 8)
        return 1;
    double Lx = atof(argv[1]);
    double Ly = atof(argv[2]);
    double Lz = atof(argv[3]);
    double T = atof(argv[4]);
    int N = atoi(argv[5]);
    N++;
    int K = atoi(argv[6]);
    int ATTEMPTS = atoi(argv[7]);

    double total_time = 0;


    for (int attempt = 0; attempt < ATTEMPTS; attempt++)
    {
        double start = omp_get_wtime();

        double step_x = Lx / (N - 1);
        double step_y = Ly / (N - 1);
        double step_z = Lz / (N - 1);
        double step_t = T / (K - 1);

        double a_t = M_PI * std::sqrt(4 / (Lx * Lx) + 16 / (Ly * Ly) + 36 / (Lz * Lz));
        double sin_x[N];
        double sin_y[N];
        double sin_z[N];

        int N2 = N * N;
        int N3 = N2 * N;

        double *grid = (double*) malloc(N * N * N * 3 * sizeof(double));

        #pragma omp parallel for
        for (int i = 0; i < N; i++)
        {
            sin_x[i] = std::sin(2 * M_PI * i * step_x / Lx);
            sin_y[i] = std::sin(4 * M_PI * i * step_y / Ly);
            sin_z[i] = std::sin(6 * M_PI * i * step_z / Lz) ;
        }

        #pragma omp parallel
        {
        #pragma omp for
        for (int i = 0; i < N; i++)
        {
            for (int j = 0; j < N; j++)
            {
                for (int k = 0; k < N; k++)
                {
                    grid[i * N2 + j * N + k] = sin_x[k] * sin_y[j] * sin_z[i];
                }
            }
        }
        }

        double error = 0;

        double cos_t = std::cos(a_t * step_t);

        #pragma omp parallel
        {
        #pragma omp for
        for (int i = 0; i < N; i++)
        {
            for (int j = 0; j < N; j++)
            {
                for (int k = 0; k < N; k++)
                {
                    if (i == 0 || i == N - 1|| j == 0 || j == N - 1|| k == 0 || k == N - 1) 
                    {
                        grid[N3 + i * N2 + j * N + k] = sin_x[k] * sin_y[j] * sin_z[i] * cos_t;
                    } 
                    else 
                    {
                        int central_index = i * N2 + j * N + k;

                        grid[central_index + N3] = grid[central_index] + step_t * step_t / 2 * (
                                                            (grid[central_index - 1] - 2 * grid[central_index] + grid[central_index + 1]) / (step_x * step_x) 
                                                            + (grid[central_index - N] - 2 * grid[central_index] + grid[central_index + N]) / (step_y * step_y) 
                                                            + (grid[central_index - N2] - 2 * grid[central_index] + grid[central_index + N2]) / (step_z * step_z));
                    }
                }
            }
        }
        #pragma omp for reduction(max:error)
            for (int i = 0; i < N; i++)
            {
                for (int j = 0; j < N; j++)
                {
                    for (int k = 0; k < N; k++)
                    {
                        error = std::max(error, std::abs(grid[N3 + i * N2 + j * N + k] - sin_x[k] * sin_y[j] * sin_z[i] * cos_t));
                    }
                }
            }
        }

        for (int t = 2; t < K; t++)
        {
            double cos_t = std::cos(a_t * step_t * t);

            int curr_t = t % 3;
            int prev_t = (curr_t == 0) ? 2: curr_t - 1;
            int prev_prev_t = (prev_t == 0) ? 2: prev_t - 1;

            #pragma omp parallel
            {
            #pragma omp for
            for (int i = 1; i < N; i++)
            {
                for (int j = 1; j < N; j++)
                {
                    for (int k = 1; k < N; k++)
                    {
                        int central_index = prev_t * N3 + i * N2 + j * N + k;

                        grid[curr_t * N3 + i * N2 + j * N + k] = 2 * grid[central_index] 
                                                            - grid[prev_prev_t * N3 + i * N2 + j * N + k] + step_t * step_t * (
                                                            (grid[central_index - 1] - 2 * grid[central_index] 
                                                            + grid[central_index - k + (k + 1) % (N - 1)]) / (step_x * step_x) 
                                                            + (grid[central_index - N] - 2 * grid[central_index] 
                                                            + grid[central_index - j * N + ((j + 1) % (N - 1)) * N]) / (step_y * step_y) 
                                                            + (grid[central_index - N2] - 2 * grid[central_index] 
                                                            + grid[central_index - i * N2 + ((i + 1) % (N - 1)) * N2]) / (step_z * step_z));
                    }
                }
            }
            #pragma omp for
            for (int i = 0; i < N; i++)
            {
                for (int j = 0; j < N; j++)
                {
                    grid[curr_t * N3 + i * N2 + j * N] =  grid[curr_t * N3 + i * N2 + j * N + N - 1];
                }
            }
            #pragma omp for
            for (int i = 0; i < N; i++)
            {
                for (int k = 0; k < N; k++)
                {
                    grid[curr_t * N3 + i * N2 + k] =  grid[curr_t * N3 + i * N2 + (N - 1) * N + k];
                }
            }
            #pragma omp for
            for (int j = 0; j < N; j++)
            {
                for (int k = 0; k < N; k++)
                {
                    grid[curr_t * N3 + j * N + k] =  grid[curr_t * N3 + (N - 1) * N2 + j * N + k];
                }
            }
            

            #pragma omp for reduction(max:error)
            for (int i = 0; i < N; i++)
            {
                
                for (int j = 0; j < N; j++)
                {
                    for (int k = 0; k < N; k++)
                    {
                        error = std::max(error, std::abs(grid[curr_t * N3 + i * N2 + j * N + k] - sin_x[k] * sin_y[j] * sin_z[i] * cos_t));
                    }
                }
            }
            }
        }
        double end = omp_get_wtime();
        total_time += end - start;
        std::cout << "Максимальная погрешность запуска " << attempt + 1 << ": " << error << "\n";
    }
    
    std::cout << "Усредненное время выполнения (сек): " << total_time / ATTEMPTS << "\n";
    return 0;
}