// Paired refitted profile replay. Sum min(g, r*x) exactly at every requested x.
// A coarse lookup accelerates lower_bound only. No ratio is discretized for
// scoring.
#include <algorithm>
#include <cmath>
#include <omp.h>
#include <vector>
using namespace std;
struct Grid {
  static constexpr int bins = 8192;
  int n, lut[bins + 1];
  double scale;
  vector<double> cut, gw, rw, val;
  Grid(vector<double> c) : cut(c) {
    sort(cut.begin(), cut.end());
    n = cut.size();
    scale = cut[n / 2];
    gw.resize(n + 1);
    rw.resize(n + 1);
    val.resize(n);
    for (int i = 0; i <= bins; i++)
      lut[i] = lower_bound(cut.begin(), cut.end(),
                           i == bins ? INFINITY : scale * i / (bins - i)) -
               cut.begin();
  }
  inline void add(double g, double r, double w) {
    double x = g / r;
    int b = int(bins * x / (x + scale));
    int i = lut[b];
    while (i < n && cut[i] < x)
      ++i;
    while (i > 0 && cut[i - 1] >= x)
      --i;
    gw[i] += w * g;
    rw[i] += w * r;
  }
  void finish() {
    double a = 0, b = 0;
    for (int i = n; i >= 0; i--) {
      if (i < n)
        val[i] = b * cut[i];
      b += rw[i];
    }
    for (int i = 0; i < n; i++) {
      a += gw[i];
      val[i] += a;
    }
  }
  double get(double x) {
    return val[lower_bound(cut.begin(), cut.end(), x) - cut.begin()];
  }
};
extern "C" void run(int N, int T, int H, int B, int nth, double *Z, double *G,
                    double *y, double *W, double *out) {
#pragma omp parallel for schedule(dynamic, 2) num_threads(nth)
  for (int b = 0; b < B; b++) {
    double *w = W + b * N;
    double nw = 0, sun = 0, tot[2] = {0, 0};
    vector<int> rows;
    vector<double> ref(T, 0);
    for (int i = 0; i < N; i++)
      if (w[i]) {
        rows.push_back(i);
        nw += w[i];
        for (int t = 0; t < T; t++)
          ref[t] += w[i] * Z[T * i + t];
      }
    for (int t = 0; t < T; t++)
      tot[t % 48 >= 18 && t % 48 < 32] += ref[t];
    vector<double> cc[3];
    for (int h = 0; h < H; h++)
      for (int k = 1; k <= 8; k++) {
        cc[0].push_back((y[2 * h] + y[2 * h + 1]) / (k * (tot[0] + tot[1])));
        for (int j = 0; j < 2; j++)
          cc[j + 1].push_back(y[2 * h + j] / (k * tot[j]));
      }
    Grid A(cc[0]), X(cc[1]), D(cc[2]);
    for (int i : rows) {
      double wt = w[i];
      double *pv = G + T * i;
      for (int t = 0; t < T; t++) {
        double g = pv[t];
        if (g <= 0)
          continue;
        sun += wt * g;
        double r = ref[t];
        if (r <= 0)
          continue;
        A.add(g, r, wt);
        (t % 48 >= 18 && t % 48 < 32 ? D : X).add(g, r, wt);
      }
    }
    A.finish();
    D.finish();
    X.finish();
    for (int h = 0; h < H; h++)
      for (int k = 1; k <= 8; k++) {
        int q = 8 * h + k - 1;
        double base = k * (0.05 * sun / nw - 160);
        out[((b * 2) * H + h) * 8 + k - 1] =
            base + 0.25 * k * A.get(cc[0][q]) / nw;
        out[((b * 2 + 1) * H + h) * 8 + k - 1] =
            base + 0.25 * k * (X.get(cc[1][q]) + D.get(cc[2][q])) / nw;
      }
  }
}
