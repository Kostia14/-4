#include <iostream>
#include <vector>
#include <random>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <mpi.h>

using namespace std;

// Формула розрахунку
double calculatePolynomial(double a)
{
    return 0.0008 * pow(a, 4) - 0.017 * pow(a, 3) + 0.26 * pow(a, 2) - 0.9 * a + 2.4;
}

int main(int argc, char* argv[])
{
    MPI_Init(&argc, &argv);

    int rank, size;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int N = 0;
    int valid = 1;

    if (rank == 0)
    {
        cout << "Enter N (10000 - 1000000): ";
        cin >> N;

        if (cin.fail() || N < 10000 || N > 1000000)
        {
            cout << "Incorrect N!" << endl;
            valid = 0;
        }
    }

    MPI_Bcast(&valid, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (!valid)
    {
        MPI_Finalize();
        return 0;
    }

    MPI_Bcast(&N, 1, MPI_INT, 0, MPI_COMM_WORLD);

    vector<double> A, B, C, parallelC;

    if (rank == 0)
    {
        A.resize(N);
        B.resize(N);
        C.resize(N);
        parallelC.resize(N);

        random_device rd;
        mt19937 gen(rd());

        uniform_real_distribution<double> dist(-5.0, 5.0);

        for (int i = 0; i < N; i++)
        {
            A[i] = dist(gen);
            B[i] = dist(gen);
        }

        cout << "\nArrays A and B are ready.\n";

        cout << "\n--- MANUAL CHECK (FIRST 3 ELEMENTS) ---\n";

        cout << "Formula: C = 0.0008*a^4 - 0.017*a^3"
            << " + 0.26*a^2 - 0.9*a + 2.4\n";

        for (int i = 0; i < min(N, 3); i++)
        {
            C[i] = calculatePolynomial(A[i]);

            cout << fixed << setprecision(8);

            cout << "i = " << i << " | a = " << A[i] << " | b = " << B[i] << " | c = " << C[i] << endl;
        }

        cout << "---------------------------------------\n";
    }

    // Послідовне обчислення
    double serialSum = 0.0;
    double serialTime = 0.0;

    if (rank == 0)
    {
        double start = MPI_Wtime();

        for (int i = 0; i < N; i++)
        {
            C[i] = calculatePolynomial(A[i]);
            serialSum += C[i];
        }

        double end = MPI_Wtime();

        serialTime = end - start;
    }

    // Розподіл елементів між процесами
    vector<int> counts(size);
    vector<int> displacements(size);

    int offset = 0;

    for (int i = 0; i < size; i++)
    {
        counts[i] = N / size + (i < N % size ? 1 : 0);

        displacements[i] = offset;
        offset += counts[i];
    }

    int localN = counts[rank];

    vector<double> localA(localN);
    vector<double> localC(localN);

    MPI_Barrier(MPI_COMM_WORLD);

    double parallelStart = MPI_Wtime();

    // Розподіл масиву A
    MPI_Scatterv(
        rank == 0 ? A.data() : nullptr,
        counts.data(),
        displacements.data(),
        MPI_DOUBLE,
        localA.data(),
        localN,
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    // Паралельне обчислення
    double localSum = 0.0;

    for (int i = 0; i < localN; i++)
    {
        localC[i] = calculatePolynomial(localA[i]);
        localSum += localC[i];
    }

    // Збирання результатів у масив C
    MPI_Gatherv(
        localC.data(),
        localN,
        MPI_DOUBLE,
        rank == 0 ? parallelC.data() : nullptr,
        counts.data(),
        displacements.data(),
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    // Об'єднання часткових сум
    double parallelSum = 0.0;

    MPI_Reduce(
        &localSum,
        &parallelSum,
        1,
        MPI_DOUBLE,
        MPI_SUM,
        0,
        MPI_COMM_WORLD
    );

    double parallelEnd = MPI_Wtime();

    // Виведення результатів
    if (rank == 0)
    {
        double parallelTime = parallelEnd - parallelStart;

        double maxError = 0.0;

        for (int i = 0; i < N; i++)
        {
            double error = abs(C[i] - parallelC[i]);

            maxError = max(maxError, error);
        }

        double speedup = serialTime / parallelTime;
        double efficiency = speedup / size * 100.0;

        cout << fixed << setprecision(6);

        cout << "\n========== RESULTS ==========\n";

        cout << "Array size: " << N << endl;
        cout << "MPI processes: " << size << endl;

        cout << "Serial time: " << serialTime << " sec\n";
        cout << "Parallel time: " << parallelTime << " sec\n";

        cout << "Speedup: " << speedup << endl;
        cout << "Efficiency: " << efficiency << " %\n";

        cout << "Max error: " << maxError << endl;

        cout << "Check: "
            << (maxError < 1e-8 ? "OK" : "ERROR")
            << endl;   
    }

    MPI_Finalize();

    return 0;
}
