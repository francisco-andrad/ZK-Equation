#include <cmath>
#include <complex>
#include <cstring> // Incluído para memcpy
#include <fftw3.h>
#include <fstream>
#include <iostream>
#include <vector>

// Calculates the nonlinear term of the rhs using the 2d pseudospectral scheme
void calculate_nonlinear_rhs_fourier(fftw_complex *u_hat_in, fftw_complex *n_hat_out,
                                     const std::vector<std::vector<double>> &kx,
                                     const std::vector<std::vector<double>> &ky, fftw_plan plan_bwd,
                                     fftw_plan plan_fwd);

// Permorms the initial time evolution using a second orde implicit RK scheme
void perform_irk2_startup_step(fftw_complex *u_hat_0, fftw_complex *u_hat_1, const std::vector<std::vector<double>> &kx,
                               const std::vector<std::vector<double>> &ky, fftw_plan plan_bwd, fftw_plan plan_fwd);

// Performs the time evolution in all other steps using a CN scheme
void perform_cn_leapfrog_step(fftw_complex *u_hat_antigo, fftw_complex *u_hat_atual, fftw_complex *u_hat_novo,
                              const std::vector<std::vector<double>> &kx, const std::vector<std::vector<double>> &ky,
                              fftw_plan plan_bwd, fftw_plan plan_fwd);

// Calculates the derivative using a spectral method to be consistent
void calculate_x_derivative_fourier(const fftw_complex *u_hat, double *u_x_real,
                                    const std::vector<std::vector<double>> &kx, fftw_plan plan_bwd);
void calculate_y_derivative_fourier(const fftw_complex *u_hat, double *u_y_real,
                                    const std::vector<std::vector<double>> &kx, fftw_plan plan_bwd);

// Calculates the mass of the solution at a chosen instant
double mass_conservation_2d(const double *u_real);

// Calculates the energy of the solution at a chosen instant
double energy_conservation_2d(const double *u_real, const double *u_x_real, const double *u_y_real);

// Calculates the center of energy of the solution at a chosen instant
double energy_center_x_2d(const double *u_real, const double *u_x_real, const double *u_y_real);
double energy_center_y_2d(const double *u_real, const double *u_x_real, const double *u_y_real);

// Calculates the center of mass of the solution at a chosen instant
double mass_center_x_2d(const double *u_real);
double mass_center_y_2d(const double *u_real);
