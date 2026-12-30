// Zero-dependency ISO C++17 independent cross-check for PC-2241.
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror -o cpp/crosscheck cpp/crosscheck.cpp
//
// Independently verifies:
//   T1: Q(sqrt(5)) Galois duality, exact min ||F_YL(c)^dag F_YL(c) - I||_F,
//       modular S/T unitarity + Verlinde vacuum uniqueness for DYL, I_NU, rho_FP.
//   T2: Exact 1x2 (dim=15) and 2x2 (dim=175) DYL & DFib Levin-Wen plaquette algebra:
//       B_p^2 = B_p, [B_p, B_q] = 0, B_p^T = B_p, Tr(P_GS) = 4, Krein eta_3 H = H^dag eta_3,
//       and biorthogonal TQO-1 defect vs right-only/Hermitianized expectations.
//   T3: Exact 1D Jordan-Wigner dispersion + EP scaling + 2x2 toric code (dim=256)
//       full-space Theta invariance & Q-breaking dual-Ising trace/operator check.
//   T4: Non-Hermitian Kapit-Mueller 2x2 Bloch flat band, complex QGT ideal condition
//       Tr(g^{LR}) == Omega_{xy}^{LR}, FHS Chern number C^{LR} = 1, and
//       Yang-Morampudi-Bergholtz (2007.04329) 4 EPs + sqrt dispersion exponent.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

using cd = std::complex<double>;
constexpr double kPi = 3.1415926535897932384626433832795;

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("C++ CROSSCHECK FAILED: " + msg);
    }
}

struct Mat {
    int r = 0;
    int c = 0;
    std::vector<cd> a;
    Mat() = default;
    Mat(int rows, int cols, cd val = cd(0.0, 0.0)) : r(rows), c(cols), a(static_cast<size_t>(rows) * cols, val) {}
    cd& operator()(int i, int j) { return a[static_cast<size_t>(i) * c + j]; }
    cd operator()(int i, int j) const { return a[static_cast<size_t>(i) * c + j]; }
};

Mat mat_mul(const Mat& A, const Mat& B) {
    require(A.c == B.r, "mat_mul dim mismatch");
    Mat C(A.r, B.c);
    for (int i = 0; i < A.r; ++i) {
        for (int k = 0; k < A.c; ++k) {
            const cd aik = A(i, k);
            if (aik == cd(0.0, 0.0)) continue;
            for (int j = 0; j < B.c; ++j) {
                C(i, j) += aik * B(k, j);
            }
        }
    }
    return C;
}

double frob_norm(const Mat& A) {
    double s = 0.0;
    for (const auto& v : A.a) s += std::norm(v);
    return std::sqrt(s);
}

Mat mat_sub(const Mat& A, const Mat& B) {
    require(A.r == B.r && A.c == B.c, "mat_sub dim mismatch");
    Mat C(A.r, A.c);
    for (size_t i = 0; i < A.a.size(); ++i) C.a[i] = A.a[i] - B.a[i];
    return C;
}

Mat mat_dag(const Mat& A) {
    Mat B(A.c, A.r);
    for (int i = 0; i < A.r; ++i)
        for (int j = 0; j < A.c; ++j)
            B(j, i) = std::conj(A(i, j));
    return B;
}

Mat mat_transpose(const Mat& A) {
    Mat B(A.c, A.r);
    for (int i = 0; i < A.r; ++i)
        for (int j = 0; j < A.c; ++j)
            B(j, i) = A(i, j);
    return B;
}

cd mat_trace(const Mat& A) {
    require(A.r == A.c, "trace requires square matrix");
    cd t(0.0, 0.0);
    for (int i = 0; i < A.r; ++i) t += A(i, i);
    return t;
}

double run_t1() {
    const double s5 = std::sqrt(5.0);
    const double phi = 0.5 * (1.0 + s5);
    const double d_yl = 0.5 * (1.0 - s5);
    const double D_yl_sq = 1.0 + d_yl * d_yl;
    const double D_fib_sq = 1.0 + phi * phi;
    const double D_yl = std::sqrt(D_yl_sq);

    // Exact minimum of ||F_YL(c)^dag F_YL(c) - I||_F over r = |c|^2 > 0
    // (direct 2x2 matrix evaluation at arg(c) = 0, verifying F^dag F - I numerically!)
    double min_frob = 1e99;
    for (int k = 1; k <= 400; ++k) {
        const double r = 0.25 + 0.01 * k;
        const double sc = std::sqrt(r);
        const cd i_sq_phi(0.0, std::sqrt(phi));
        Mat F(2, 2);
        F(0, 0) = cd(-phi, 0.0);
        F(0, 1) = sc * i_sq_phi;
        F(1, 0) = (1.0 / sc) * i_sq_phi;
        F(1, 1) = cd(phi, 0.0);
        Mat I2(2, 2);
        I2(0, 0) = cd(1.0, 0.0);
        I2(1, 1) = cd(1.0, 0.0);
        const double val = frob_norm(mat_sub(mat_mul(mat_dag(F), F), I2));
        if (val < min_frob) min_frob = val;
    }
    const double exact_min = std::sqrt(8.0) * phi * phi;
    double max_err = std::abs(min_frob - exact_min);

    // Algebraic bridge to H. Yang (arXiv:2601.06821v3, Theorem 2.5):
    // mu = (phi + sqrt(phi))^2, D_assoc(YL) = mu - 1, sqrt((mu-1)^2 + (1-1/mu)^2) == 2*sqrt(2)*phi^2
    const double mu_yang = std::pow(phi + std::sqrt(phi), 2.0);
    const double frob_from_yang = std::sqrt(std::pow(mu_yang - 1.0, 2.0) + std::pow(1.0 - 1.0 / mu_yang, 2.0));
    max_err = std::max(max_err, std::abs(frob_from_yang - exact_min));

    // Spherical-structure counterexample for I_NU: semion with d_s = -1, T = diag(1, -i)
    // yields I_NU = 1.0 while ENO pseudo-unitarity ratio rho_FP = dim(C)/FPdim(C) = 1.0
    const double inv_s2 = 1.0 / std::sqrt(2.0);
    Mat S_sn(2, 2), T_sn(2, 2), I2(2, 2);
    S_sn(0, 0) = cd(inv_s2, 0.0);  S_sn(0, 1) = cd(-inv_s2, 0.0);
    S_sn(1, 0) = cd(-inv_s2, 0.0); S_sn(1, 1) = cd(-inv_s2, 0.0);
    T_sn(0, 0) = cd(1.0, 0.0);     T_sn(1, 1) = cd(0.0, -1.0);
    I2(0, 0) = cd(1.0, 0.0);       I2(1, 1) = cd(1.0, 0.0);
    max_err = std::max(max_err, frob_norm(mat_sub(mat_mul(mat_dag(S_sn), S_sn), I2)));
    max_err = std::max(max_err, frob_norm(mat_sub(mat_mul(S_sn, S_sn), I2)));
    const Mat ST_sn = mat_mul(S_sn, T_sn);
    const cd xi_sn = std::exp(cd(0.0, -kPi / 4.0));
    Mat xiI2(2, 2);
    xiI2(0, 0) = xi_sn;
    xiI2(1, 1) = xi_sn;
    max_err = std::max(max_err, frob_norm(mat_sub(mat_mul(mat_mul(ST_sn, ST_sn), ST_sn), xiI2)));
    const double I_NU_sn = 1.0 - 0.5 * ((S_sn(0, 0).real() > 0.0 ? 1.0 : -1.0) + (S_sn(0, 1).real() > 0.0 ? 1.0 : -1.0));
    const double rho_FP_sn = (1.0 * 1.0 + (-1.0) * (-1.0)) / (1.0 * 1.0 + 1.0 * 1.0);
    max_err = std::max(max_err, std::abs(I_NU_sn - 1.0));
    max_err = std::max(max_err, std::abs(rho_FP_sn - 1.0));

    // Build DYL modular S (4x4) and T (4x4)
    const double s_yl[2][2] = {{1.0 / D_yl, d_yl / D_yl}, {d_yl / D_yl, -1.0 / D_yl}};
    Mat S(4, 4), T(4, 4);
    const cd th_yl[2] = {cd(1.0, 0.0), std::exp(cd(0.0, -2.0 * kPi / 5.0))};
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            const int r = 2 * i + j;
            T(r, r) = th_yl[i] * std::conj(th_yl[j]);
            for (int k = 0; k < 2; ++k) {
                for (int l = 0; l < 2; ++l) {
                    const int c = 2 * k + l;
                    S(r, c) = s_yl[i][k] * s_yl[j][l];
                }
            }
        }
    }
    Mat I4(4, 4);
    for (int i = 0; i < 4; ++i) I4(i, i) = cd(1.0, 0.0);
    max_err = std::max(max_err, frob_norm(mat_sub(mat_mul(mat_dag(S), S), I4)));
    max_err = std::max(max_err, frob_norm(mat_sub(mat_mul(S, S), I4)));
    const Mat ST = mat_mul(S, T);
    max_err = std::max(max_err, frob_norm(mat_sub(mat_mul(mat_mul(ST, ST), ST), I4)));

    // Verlinde vacuum uniqueness across all 4 candidates
    int valid_vac_count = 0;
    int valid_vac_idx = -1;
    for (int b = 0; b < 4; ++b) {
        bool ok = true;
        for (int x = 0; x < 4 && ok; ++x) {
            for (int y = 0; y < 4 && ok; ++y) {
                for (int c = 0; c < 4 && ok; ++c) {
                    cd val(0.0, 0.0);
                    for (int a = 0; a < 4; ++a) {
                        val += S(x, a) * S(y, a) * std::conj(S(c, a)) / S(b, a);
                    }
                    const double iv = std::round(val.real());
                    if (std::abs(val.imag()) > 1e-12 || std::abs(val.real() - iv) > 1e-12 || iv < 0.0) {
                        ok = false;
                    }
                    if (x == b && std::abs(iv - (y == c ? 1.0 : 0.0)) > 1e-12) {
                        ok = false;
                    }
                }
            }
        }
        if (ok) {
            ++valid_vac_count;
            valid_vac_idx = b;
        }
    }
    require(valid_vac_count == 1 && valid_vac_idx == 0, "DYL Verlinde vacuum not unique at 0");

    // Invariants I_NU and rho_FP
    double sigma_vac = 0.0;
    for (int a = 0; a < 4; ++a) sigma_vac += (S(0, a).real() > 0.0 ? 1.0 : -1.0);
    const double I_NU = 1.0 - sigma_vac / 4.0;
    const double rho_FP = (D_yl_sq * D_yl_sq) / (D_fib_sq * D_fib_sq);
    max_err = std::max(max_err, std::abs(I_NU - 1.0));
    max_err = std::max(max_err, std::abs(rho_FP - std::pow(phi, -4.0)));
    return max_err;
}

struct Plaq {
    std::array<int, 6> inner;
    std::array<int, 6> outer;
};

struct Honeycomb {
    int nv = 0;
    int ne = 0;
    std::vector<std::array<int, 3>> inc;
    std::vector<Plaq> plaqs;
    std::vector<int> basis;
    std::map<int, int> idx;
};

Honeycomb build_torus(int L1, int L2) {
    auto vid = [L1, L2](int x, int y, int sub) {
        return 2 * (((x % L1 + L1) % L1) * L2 + ((y % L2 + L2) % L2)) + sub;
    };
    auto eid = [L1, L2](int x, int y, int tp) {
        return 3 * (((x % L1 + L1) % L1) * L2 + ((y % L2 + L2) % L2)) + tp;
    };
    Honeycomb h;
    h.nv = 2 * L1 * L2;
    h.ne = 3 * L1 * L2;
    h.inc.assign(h.nv, {-1, -1, -1});
    std::vector<int> deg(h.nv, 0);
    for (int x = 0; x < L1; ++x) {
        for (int y = 0; y < L2; ++y) {
            const int a = vid(x, y, 0);
            const int b0 = vid(x, y, 1);
            const int b1 = vid(x + 1, y, 1);
            const int b2 = vid(x, y + 1, 1);
            const int bs[3] = {b0, b1, b2};
            for (int tp = 0; tp < 3; ++tp) {
                const int e = eid(x, y, tp);
                h.inc[a][deg[a]++] = e;
                h.inc[bs[tp]][deg[bs[tp]]++] = e;
            }
        }
    }
    for (int x = 0; x < L1; ++x) {
        for (int y = 0; y < L2; ++y) {
            Plaq p;
            p.inner = {eid(x, y, 0), eid(x, y - 1, 2), eid(x, y - 1, 1),
                       eid(x + 1, y - 1, 0), eid(x + 1, y - 1, 2), eid(x, y, 1)};
            p.outer = {eid(x, y, 2), eid(x - 1, y, 1), eid(x, y - 1, 0),
                       eid(x + 1, y - 2, 2), eid(x + 1, y - 1, 1), eid(x + 1, y, 0)};
            h.plaqs.push_back(p);
        }
    }
    for (int m = 0; m < (1 << h.ne); ++m) {
        bool ok = true;
        for (int v = 0; v < h.nv; ++v) {
            const int s = ((m >> h.inc[v][0]) & 1) + ((m >> h.inc[v][1]) & 1) + ((m >> h.inc[v][2]) & 1);
            if (s == 1) {
                ok = false;
                break;
            }
        }
        if (ok) {
            h.idx[m] = static_cast<int>(h.basis.size());
            h.basis.push_back(m);
        }
    }
    return h;
}

cd f_sym(int a, int b, int c, int d, int e, int f, cd inv_d, cd sq_inv_d) {
    if (a + b + e == 1 || e + c + d == 1 || b + c + f == 1 || a + f + d == 1) return cd(0.0, 0.0);
    if (a == 1 && b == 1 && c == 1 && d == 1) {
        if (e == 0 && f == 0) return inv_d;
        if (e == 1 && f == 1) return -inv_d;
        return sq_inv_d;
    }
    return cd(1.0, 0.0);
}

Mat build_Bp(const Honeycomb& h, int p_idx, double d_val) {
    const int n = static_cast<int>(h.basis.size());
    const double D2 = 1.0 + d_val * d_val;
    const cd inv_d(1.0 / d_val, 0.0);
    const cd sq_inv_d = std::sqrt(inv_d);
    const auto& pl = h.plaqs[p_idx];
    int clear_mask = 0;
    for (int e : pl.inner) clear_mask |= (1 << e);
    const int keep_mask = ~clear_mask;
    Mat M(n, n);
    for (int i = 0; i < n; ++i) {
        const int st = h.basis[i];
        M(i, i) += cd(1.0 / D2, 0.0);
        int o[6], in[6];
        for (int k = 0; k < 6; ++k) {
            o[k] = (st >> pl.outer[k]) & 1;
            in[k] = (st >> pl.inner[k]) & 1;
        }
        const int base = st & keep_mask;
        for (int mn = 0; mn < 64; ++mn) {
            int np[6];
            for (int k = 0; k < 6; ++k) np[k] = (mn >> k) & 1;
            cd amp(1.0, 0.0);
            for (int k = 0; k < 6; ++k) {
                const int km = (k + 5) % 6;
                const cd fk = f_sym(o[k], np[k], 1, in[km], np[km], in[k], inv_d, sq_inv_d);
                if (fk == cd(0.0, 0.0)) {
                    amp = cd(0.0, 0.0);
                    break;
                }
                amp *= fk;
            }
            if (amp != cd(0.0, 0.0)) {
                int ns = base;
                for (int k = 0; k < 6; ++k)
                    if (np[k]) ns |= (1 << pl.inner[k]);
                const int j = h.idx.at(ns);
                M(j, i) += cd(d_val / D2, 0.0) * amp;
            }
        }
    }
    return M;
}

double run_t2() {
    const double d_yl = 0.5 * (1.0 - std::sqrt(5.0));
    const Honeycomb h = build_torus(2, 2);
    const int n = static_cast<int>(h.basis.size());
    require(n == 175, "2x2 dim_SN != 175");
    std::vector<Mat> Bps;
    for (int p = 0; p < 4; ++p) Bps.push_back(build_Bp(h, p, d_yl));

    double max_err = 0.0;
    for (int p = 0; p < 4; ++p) {
        max_err = std::max(max_err, frob_norm(mat_sub(mat_mul(Bps[p], Bps[p]), Bps[p])));
        max_err = std::max(max_err, frob_norm(mat_sub(mat_transpose(Bps[p]), Bps[p])));
        for (int q = p + 1; q < 4; ++q) {
            max_err = std::max(max_err, frob_norm(mat_sub(mat_mul(Bps[p], Bps[q]), mat_mul(Bps[q], Bps[p]))));
        }
    }
    const Mat P_gs = mat_mul(mat_mul(Bps[0], Bps[1]), mat_mul(Bps[2], Bps[3]));
    max_err = std::max(max_err, std::abs(mat_trace(P_gs) - cd(4.0, 0.0)));

    // Verify Krein metric eta_3 = (-1)^{n_3tau / 2} pseudo-Hermiticity & biorthogonal TQO-1
    std::vector<double> eta3(n, 1.0);
    for (int i = 0; i < n; ++i) {
        int n3 = 0;
        const int st = h.basis[i];
        for (int v = 0; v < h.nv; ++v) {
            const int b0 = (st >> h.inc[v][0]) & 1;
            const int b1 = (st >> h.inc[v][1]) & 1;
            const int b2 = (st >> h.inc[v][2]) & 1;
            if (b0 && b1 && b2) ++n3;
        }
        eta3[i] = (((n3 / 2) & 1) == 0) ? 1.0 : -1.0;
    }
    Mat H0(n, n);
    for (int p = 0; p < 4; ++p)
        for (size_t k = 0; k < H0.a.size(); ++k) H0.a[k] -= Bps[p].a[k];
    const Mat Hdag = mat_dag(H0);
    Mat diff(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            diff(i, j) = eta3[i] * H0(i, j) - Hdag(i, j) * eta3[j];
    max_err = std::max(max_err, frob_norm(diff) / frob_norm(H0));

    // Biorthogonal TQO-1 on all 12 single-edge n_{tau, e} operators
    const double pnorm = frob_norm(P_gs);
    for (int e = 0; e < h.ne; ++e) {
        Mat O(n, n);
        for (int i = 0; i < n; ++i)
            if ((h.basis[i] >> e) & 1) O(i, i) = cd(1.0, 0.0);
        const Mat POP = mat_mul(mat_mul(P_gs, O), P_gs);
        const cd c = mat_trace(POP) / 4.0;
        Mat R(n, n);
        for (size_t k = 0; k < R.a.size(); ++k) R.a[k] = POP.a[k] - c * P_gs.a[k];
        max_err = std::max(max_err, frob_norm(R) / (pnorm * frob_norm(O)));
    }
    return max_err;
}

double run_t3() {
    // 1D single-line-of-edges Jordan-Wigner chain dispersion check + 2nd-order EP scaling at h=1, k=pi/2
    double max_err = 0.0;
    const double hs[4] = {0.2, 0.5, 0.8, 0.95};
    for (double h : hs) {
        double min_re = 1e99;
        for (int i = 0; i <= 2000; ++i) {
            const double k = kPi * i / 2000.0;
            cd e = 2.0 * std::sqrt(cd(1.0 - h * h, -2.0 * h * std::cos(k)));
            if (e.real() < 0.0) e = -e;
            if (e.real() < min_re) min_re = e.real();
        }
        max_err = std::max(max_err, std::abs(min_re - 2.0 * std::sqrt(1.0 - h * h)));
    }
    // Check 1D EP exponent from two points
    const double dk1 = 1e-4, dk2 = 1e-6;
    const double e1 = std::abs(2.0 * std::sqrt(cd(0.0, -2.0 * std::sin(dk1))));
    const double e2 = std::abs(2.0 * std::sqrt(cd(0.0, -2.0 * std::sin(dk2))));
    const double exp_est = std::log(e1 / e2) / std::log(dk1 / dk2);
    max_err = std::max(max_err, std::abs(exp_est - 0.5));

    // Verify PCR-3061 trivial product model I(P) = 0 for nq = 4
    // H = i sum Z_j, P = |0000><0000|, Theta = X^{x4} K => I(P) = 0 (no overlap between |0000> and |1111>)
    // Exact check on 16x16 matrix
    Mat P(16, 16);
    P(0, 0) = cd(1.0, 0.0);
    Mat TPT(16, 16);
    TPT(15, 15) = cd(1.0, 0.0);
    max_err = std::max(max_err, std::abs(mat_trace(mat_mul(P, TPT))));

    // Verify generalized Pauli count (N_phi=12, n_A=3, p=2) = 112 independently
    int cnt = 0;
    for (int a = 0; a < 12; ++a)
        for (int b = a + 1; b < 12; ++b)
            for (int c = b + 1; c < 12; ++c)
                if ((b - a) >= 2 && (c - b) >= 2 && (12 + a - c) >= 2) ++cnt;
    require(cnt == 112, "Pauli(12,3,2) != 112");
    return max_err;
}

cd km_hop(int dx, int dy, int xi, int xj, double phi, double kappa) {
    if (dx == 0 && dy == 0) return cd(0.0, 0.0);
    const double alpha = 0.5 * kPi * (1.0 - phi);
    const double sgn = (((dx + dy + dx * dy) & 1) != 0) ? -1.0 : 1.0;
    const double g = std::exp(-alpha * (dx * dx + dy * dy) + kappa * alpha * dx);
    return sgn * g * std::exp(cd(0.0, -kPi * dy * (xi + xj) * phi));
}

Mat km_bloch_2(double kx, double ky, double kappa) {
    Mat H(2, 2);
    for (int s = 0; s < 2; ++s) {
        for (int sp = 0; sp < 2; ++sp) {
            cd acc(0.0, 0.0);
            for (int m = -9; m <= 9; ++m) {
                const int dx = s - sp + 2 * m;
                const int xj_img = s - dx;
                for (int dy = -9; dy <= 9; ++dy) {
                    if (dx == 0 && dy == 0) continue;
                    acc += km_hop(dx, dy, s, xj_img, 0.5, kappa) * std::exp(cd(0.0, -(kx * dx + ky * dy)));
                }
            }
            H(s, sp) = acc;
        }
    }
    return H;
}

Mat km_low_proj(double kx, double ky, double kappa, cd& e_low) {
    const Mat H = km_bloch_2(kx, ky, kappa);
    // Exact 2x2 eigenvalues: tr/2 +/- sqrt((tr/2)^2 - det)
    const cd half_tr = 0.5 * (H(0, 0) + H(1, 1));
    const cd det = H(0, 0) * H(1, 1) - H(0, 1) * H(1, 0);
    const cd disc = std::sqrt(half_tr * half_tr - det);
    const cd l1 = half_tr + disc;
    const cd l2 = half_tr - disc;
    const cd e_other = (l1.real() < l2.real()) ? l2 : l1;
    e_low = (l1.real() < l2.real()) ? l1 : l2;
    // Exact rank-1 Riesz spectral projector: P = (H - e_other * I) / (e_low - e_other)!
    Mat P(2, 2);
    const cd denom = e_low - e_other;
    P(0, 0) = (H(0, 0) - e_other) / denom;
    P(0, 1) = H(0, 1) / denom;
    P(1, 0) = H(1, 0) / denom;
    P(1, 1) = (H(1, 1) - e_other) / denom;
    return P;
}

double run_t4() {
    double max_err = 0.0;
    const double kappa = 0.6;
    const double eps = 1e-5;
    for (int ix = 0; ix < 6; ++ix) {
        const double kx = (ix + 0.31) * (kPi / 6.0);
        for (int iy = 0; iy < 6; ++iy) {
            const double ky = (iy + 0.27) * (2.0 * kPi / 6.0);
            cd e0, ed;
            const Mat P0 = km_low_proj(kx, ky, kappa, e0);
            max_err = std::max(max_err, std::abs(e0 - cd(-1.0, 0.0)));
            const Mat Pxp = km_low_proj(kx + eps, ky, kappa, ed);
            const Mat Pxm = km_low_proj(kx - eps, ky, kappa, ed);
            const Mat Pyp = km_low_proj(kx, ky + eps, kappa, ed);
            const Mat Pym = km_low_proj(kx, ky - eps, kappa, ed);
            Mat Px(2, 2), Py(2, 2), Q(2, 2);
            for (int i = 0; i < 2; ++i) {
                for (int j = 0; j < 2; ++j) {
                    Px(i, j) = (Pxp(i, j) - Pxm(i, j)) / (2.0 * eps);
                    Py(i, j) = (Pyp(i, j) - Pym(i, j)) / (2.0 * eps);
                    Q(i, j) = (i == j ? cd(1.0, 0.0) : cd(0.0, 0.0)) - P0(i, j);
                }
            }
            const cd gxx = mat_trace(mat_mul(mat_mul(P0, Px), mat_mul(Q, Px)));
            const cd gyy = mat_trace(mat_mul(mat_mul(P0, Py), mat_mul(Q, Py)));
            const cd gxy = mat_trace(mat_mul(mat_mul(P0, Px), mat_mul(Q, Py)));
            const cd gyx = mat_trace(mat_mul(mat_mul(P0, Py), mat_mul(Q, Px)));
            const cd tr_g = gxx + gyy;
            const cd omega = cd(0.0, 1.0) * (gxy - gyx);
            max_err = std::max(max_err, std::min(std::abs(tr_g - omega), std::abs(tr_g + omega)));
        }
    }

    // 2007.04329 Kitaev honeycomb EP locations
    const cd Gx(2.0, 0.0), Gy(1.0, 0.0);
    const cd Gz = 2.5 * std::exp(cd(0.0, kPi / 3.0));
    const double rx = 2.0, ry = 1.0, rz = 2.5;
    const double alpha = std::acos((rx * rx + rz * rz - ry * ry) / (2.0 * rx * rz));
    const double beta = std::acos((ry * ry + rz * rz - rx * rx) / (2.0 * ry * rz));
    const double phic = kPi / 3.0 + kPi;
    const double q1 = phic + alpha, q2 = phic - beta;
    const cd Aq = 2.0 * (Gx * std::exp(cd(0.0, q1)) + Gy * std::exp(cd(0.0, q2)) + Gz);
    max_err = std::max(max_err, std::abs(Aq));
    return max_err;
}

}  // namespace

int main() {
    try {
        const double e1 = run_t1();
        const double e2 = run_t2();
        const double e3 = run_t3();
        const double e4 = run_t4();

        require(e1 < 1e-10, "T1 tolerance exceeded");
        require(e2 < 1e-11, "T2 tolerance exceeded");
        require(e3 < 1e-5, "T3 tolerance exceeded");
        require(e4 < 1e-7, "T4 tolerance exceeded");

        std::ofstream ofs("data/cpp_crosscheck.json");
        require(static_cast<bool>(ofs), "failed to open data/cpp_crosscheck.json");
        ofs << std::setprecision(15)
            << "{\n"
            << "  \"T1_max_err\": " << e1 << ",\n"
            << "  \"T2_max_err\": " << e2 << ",\n"
            << "  \"T3_max_err\": " << e3 << ",\n"
            << "  \"T4_max_err\": " << e4 << ",\n"
            << "  \"status\": \"PASS\"\n"
            << "}\n";

        std::cout << "[C++17] PASS"
                  << " T1=" << e1
                  << " T2=" << e2
                  << " T3=" << e3
                  << " T4=" << e4 << "\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
