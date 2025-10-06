#include "../include/functions.hpp"

using Complex = std::complex<double>;

const int Nx = 1024;
const int Ny = 1024;
const double Lx = 200.0;
const double Ly = 200.0;
const double T_FINAL = 0.2;
const double DT = 0.0001;

const double P = 2.0;
const double MU = 1.0;

const double SOLITON_AMP = 12.0;
const double SOLITON_X0 = 0.0;
const double GAUSS_AMP = 10.0;
const double GAUSS_X0 = 0.0;
const double GAUSS_Y0 = 0.0;
const double GAUSS_WIDTH_X = 5.0;
const double GAUSS_WIDTH_Y = 5.0;

const double LUMP_AMP = 24.0;
const double LUMP_X0 = 0.0;
const double LUMP_Y0 = 0.0;
const double LUMP_A = 3.0;
const double LUMP_B = 12.0;
const double LUMP_C = 1.0;

const double DX = Lx / Nx;
const double DY = Ly / Ny;
const int NUM_COEFFS = Ny * (Nx / 2 + 1);

void calculate_nonlinear_rhs_fourier(fftw_complex *u_hat_in, fftw_complex *n_hat_out,
                                     const std::vector<std::vector<double>> &kx,
                                     const std::vector<std::vector<double>> &ky, fftw_plan plan_bwd, fftw_plan plan_fwd)
{
    double *u_real = (double *)fftw_malloc(sizeof(double) * Ny * Nx);
    fftw_complex *u_hat_dealiased = (fftw_complex *)fftw_malloc(sizeof(fftw_complex) * NUM_COEFFS);

    memcpy(u_hat_dealiased, u_hat_in, sizeof(fftw_complex) * NUM_COEFFS);

    int k_cutoff_x = Nx / 3;
    int k_cutoff_y = Ny / 3;
    for (int i = 0; i < Ny; ++i)
    {
        for (int j = 0; j < Nx / 2 + 1; ++j)
        {
            if (j > k_cutoff_x || std::abs(ky[i][j]) > (2.0 * M_PI * k_cutoff_y / Ly))
            {
                int index = i * (Nx / 2 + 1) + j;
                u_hat_dealiased[index][0] = 0.0;
                u_hat_dealiased[index][1] = 0.0;
            }
        }
    }

    fftw_execute_dft_c2r(plan_bwd, u_hat_dealiased, u_real);

    double norm_factor = 1.0 / (double)(Nx * Ny);
    for (int i = 0; i < Ny * Nx; ++i)
    {
        double u_val = u_real[i] * norm_factor;
        u_real[i] = pow(u_val, P);
    }

    fftw_execute_dft_r2c(plan_fwd, u_real, n_hat_out);

    for (int i = 0; i < Ny; ++i)
    {
        for (int j = 0; j < Nx / 2 + 1; ++j)
        {
            int index = i * (Nx / 2 + 1) + j;
            Complex nonlin_term = Complex(n_hat_out[index][0], n_hat_out[index][1]);
            Complex ikx = Complex(0.0, kx[i][j]);
            Complex result = -MU * ikx * nonlin_term;
            n_hat_out[index][0] = result.real();
            n_hat_out[index][1] = result.imag();
        }
    }

    fftw_free(u_real);
    fftw_free(u_hat_dealiased);
}

void perform_irk2_startup_step(fftw_complex *u_hat_0, fftw_complex *u_hat_1, const std::vector<std::vector<double>> &kx,
                               const std::vector<std::vector<double>> &ky, fftw_plan plan_bwd, fftw_plan plan_fwd)
{
    fftw_complex *u_hat_half_guess = (fftw_complex *)fftw_malloc(sizeof(fftw_complex) * NUM_COEFFS);
    fftw_complex *u_hat_half_new = (fftw_complex *)fftw_malloc(sizeof(fftw_complex) * NUM_COEFFS);
    fftw_complex *n_hat_half = (fftw_complex *)fftw_malloc(sizeof(fftw_complex) * NUM_COEFFS);
    memcpy(u_hat_half_guess, u_hat_0, sizeof(fftw_complex) * NUM_COEFFS);
    int iter = 0;
    const int max_iter = 100;
    const double tol = 1e-10;

    std::cout << "  Iniciando iteracao de ponto fixo..." << std::endl;
    while (iter < max_iter)
    {
        calculate_nonlinear_rhs_fourier(u_hat_half_guess, n_hat_half, kx, ky, plan_bwd, plan_fwd);
        for (int i = 0; i < Ny; ++i)
        {
            for (int j = 0; j < Nx / 2 + 1; ++j)
            {
                int index = i * (Nx / 2 + 1) + j;
                double kx_val = kx[i][j];
                double ky_val = ky[i][j];
                Complex L_op = Complex(0.0, kx_val * (kx_val * kx_val + ky_val * ky_val));
                Complex u0 = Complex(u_hat_0[index][0], u_hat_0[index][1]);
                Complex n_half = Complex(n_hat_half[index][0], n_hat_half[index][1]);
                Complex numerator = u0 + (DT / 2.0) * n_half;
                Complex denominator = 1.0 + (DT / 2.0) * L_op;
                Complex u_new = numerator / denominator;
                u_hat_half_new[index][0] = u_new.real();
                u_hat_half_new[index][1] = u_new.imag();
            }
        }

        double error = 0.0;
        for (int i = 0; i < NUM_COEFFS; ++i)
        {
            double diff_real = u_hat_half_new[i][0] - u_hat_half_guess[i][0];
            double diff_imag = u_hat_half_new[i][1] - u_hat_half_guess[i][1];
            error += diff_real * diff_real + diff_imag * diff_imag;
        }
        error = sqrt(error / (double)NUM_COEFFS); // Erro médio

        memcpy(u_hat_half_guess, u_hat_half_new, sizeof(fftw_complex) * NUM_COEFFS);

        if (error < tol)
        {
            std::cout << "  Ponto fixo convergiu em " << iter + 1 << " iteracoes." << std::endl;
            break;
        }
        iter++;
        if (iter >= max_iter)
        {
            std::cout << "  AVISO: Iteracao de ponto fixo nao convergiu! Erro = " << error << std::endl;
            break;
        }
    }

    for (int i = 0; i < NUM_COEFFS; ++i)
    {
        u_hat_1[i][0] = 2.0 * u_hat_half_new[i][0] - u_hat_0[i][0];
        u_hat_1[i][1] = 2.0 * u_hat_half_new[i][1] - u_hat_0[i][1];
    }

    fftw_free(u_hat_half_guess);
    fftw_free(u_hat_half_new);
    fftw_free(n_hat_half);
}

void perform_cn_leapfrog_step(fftw_complex *u_hat_antigo, fftw_complex *u_hat_atual, fftw_complex *u_hat_novo,
                              const std::vector<std::vector<double>> &kx, const std::vector<std::vector<double>> &ky,
                              fftw_plan plan_bwd, fftw_plan plan_fwd)
{
    fftw_complex *n_hat = (fftw_complex *)fftw_malloc(sizeof(fftw_complex) * NUM_COEFFS);
    calculate_nonlinear_rhs_fourier(u_hat_atual, n_hat, kx, ky, plan_bwd, plan_fwd);
    for (int i = 0; i < Ny; ++i)
    {
        for (int j = 0; j < Nx / 2 + 1; ++j)
        {
            int index = i * (Nx / 2 + 1) + j;
            double kx_val = kx[i][j];
            double ky_val = ky[i][j];
            Complex L_op = Complex(0.0, kx_val * (kx_val * kx_val + ky_val * ky_val));
            Complex u_antigo = Complex(u_hat_antigo[index][0], u_hat_antigo[index][1]);
            Complex n_atual = Complex(n_hat[index][0], n_hat[index][1]);
            Complex numerator = u_antigo * (1.0 / (2.0 * DT) - 0.5 * L_op) + n_atual;
            Complex denominator = (1.0 / (2.0 * DT) + 0.5 * L_op);
            Complex u_novo = numerator / denominator;
            u_hat_novo[index][0] = u_novo.real();
            u_hat_novo[index][1] = u_novo.imag();
        }
    }
    fftw_free(n_hat);
}

double mass_conservation_2d(const double *u_real)
{
    double sum = 0.0;
    double norm_factor = 1.0 / (double)(Nx * Ny);

    for (int i = 0; i < Ny * Nx; ++i)
    {
        double u_val = u_real[i] * norm_factor;
        sum += u_val * u_val;
    }

    return sum * DX * DY;
}

void calculate_x_derivative_fourier(const fftw_complex *u_hat, double *u_x_real,
                                    const std::vector<std::vector<double>> &kx, fftw_plan plan_bwd)
{

    fftw_complex *ux_hat = (fftw_complex *)fftw_malloc(sizeof(fftw_complex) * NUM_COEFFS);

    for (int i = 0; i < Ny; ++i)
    {
        for (int j = 0; j < Nx / 2 + 1; ++j)
        {
            int index = i * (Nx / 2 + 1) + j;
            Complex u_hat_comp(u_hat[index][0], u_hat[index][1]);
            Complex ikx(0.0, kx[i][j]);
            Complex ux_hat_comp = ikx * u_hat_comp;
            ux_hat[index][0] = ux_hat_comp.real();
            ux_hat[index][1] = ux_hat_comp.imag();
        }
    }

    fftw_execute_dft_c2r(plan_bwd, ux_hat, u_x_real);
    fftw_free(ux_hat);
}

void calculate_y_derivative_fourier(const fftw_complex *u_hat, double *u_y_real,
                                    const std::vector<std::vector<double>> &ky, fftw_plan plan_bwd)
{

    fftw_complex *uy_hat = (fftw_complex *)fftw_malloc(sizeof(fftw_complex) * NUM_COEFFS);

    for (int i = 0; i < Ny; ++i)
    {
        for (int j = 0; j < Nx / 2 + 1; ++j)
        {
            int index = i * (Nx / 2 + 1) + j;
            Complex u_hat_comp(u_hat[index][0], u_hat[index][1]);
            Complex iky(0.0, ky[i][j]);
            Complex uy_hat_comp = iky * u_hat_comp;
            uy_hat[index][0] = uy_hat_comp.real();
            uy_hat[index][1] = uy_hat_comp.imag();
        }
    }

    fftw_execute_dft_c2r(plan_bwd, uy_hat, u_y_real);
    fftw_free(uy_hat);
}

double energy_conservation_2d(const double *u_real, const double *u_x_real, const double *u_y_real)
{
    double sum = 0.0;
    double norm_factor = 1.0 / (double)(Nx * Ny);

    for (int i = 0; i < Ny * Nx; ++i)
    {
        double u_val = u_real[i] * norm_factor;
        double ux_val = u_x_real[i] * norm_factor;
        double uy_val = u_y_real[i] * norm_factor;

        sum += 0.5 * (ux_val * ux_val + uy_val * uy_val) + (MU / (P + 1.0)) * pow(std::abs(u_val), P + 1.0);
    }
    return sum * DX * DY;
}

double mass_center_x_2d(const double *u_real)
{
    double sum = 0.0;
    double norm_factor = 1.0 / (double)(Nx * Ny);

    for (int i = 0; i < Ny; ++i)
    {
        for (int j = 0; j < Nx; ++j)
        {
            double x = -Lx / 2.0 + j * DX;
            int index = i * Nx + j;

            double u_val = u_real[index] * norm_factor;
            double mass_density = u_val * u_val;

            sum += x * mass_density;
        }
    }
    return sum * DX * DY / mass_conservation_2d(u_real);
}

double mass_center_y_2d(const double *u_real)
{
    double sum = 0.0;
    double norm_factor = 1.0 / (double)(Nx * Ny);

    for (int i = 0; i < Ny; ++i)
    {
        double y = -Ly / 2.0 + i * DY;
        for (int j = 0; j < Nx; ++j)
        {
            int index = i * Nx + j;

            double u_val = u_real[index] * norm_factor;
            double mass_density = u_val * u_val;

            sum += y * mass_density;
        }
    }
    return sum * DX * DY / mass_conservation_2d(u_real);
}

double energy_center_x_2d(const double *u_real, const double *u_x_real, const double *u_y_real)
{
    double sum = 0.0;
    double norm_factor = 1.0 / (double)(Nx * Ny);

    for (int i = 0; i < Ny; ++i)
    {
        for (int j = 0; j < Nx; ++j)
        {
            double x = -Lx / 2.0 + j * DX;
            int index = i * Nx + j;

            double u_val = u_real[i * Nx + j] * norm_factor;
            double ux_val = u_x_real[i * Nx + j] * norm_factor;
            double uy_val = u_y_real[i * Nx + j] * norm_factor;

            double energy_density =
                0.5 * (ux_val * ux_val + uy_val * uy_val) + (MU / (P + 1.0)) * pow(std::abs(u_val), P + 1.0);

            sum += x * energy_density;
        }
    }
    return sum * DX * DY / energy_conservation_2d(u_real, u_x_real, u_y_real);
}

double energy_center_y_2d(const double *u_real, const double *u_x_real, const double *u_y_real)
{
    double sum = 0.0;
    double norm_factor = 1.0 / (double)(Nx * Ny);

    for (int i = 0; i < Ny; ++i)
    {
        double y = -Ly / 2.0 + i * DY;
        for (int j = 0; j < Nx; ++j)
        {
            int index = i * Nx + j;

            double u_val = u_real[i * Nx + j] * norm_factor;
            double ux_val = u_x_real[i * Nx + j] * norm_factor;
            double uy_val = u_y_real[i * Nx + j] * norm_factor;

            double energy_density =
                0.5 * (ux_val * ux_val + uy_val * uy_val) + (MU / (P + 1.0)) * pow(std::abs(u_val), P + 1.0);

            sum += y * energy_density;
        }
    }
    return sum * DX * DY / energy_conservation_2d(u_real, u_x_real, u_y_real);
}
