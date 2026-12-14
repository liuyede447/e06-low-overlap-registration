// Read maximal cliques (one per line) from stdin and keep, for every node, the heaviest clique that contains it (the first one on ties),
// as in the official MAC demo but without storing all cliques. Usage: clique_select N weights.f32 < cliques
#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>

int main(int argc, char** argv) {
  const long n = argc == 3 ? atol(argv[1]) : 0;
  std::vector<float> W(n * n);
  FILE* f = n ? fopen(argv[2], "rb") : nullptr;
  if (!f || fread(W.data(), 4, W.size(), f) != W.size()) return 1;
  fclose(f);
  remove(argv[2]);  // the caller may be killed before it can delete the file
  std::vector<double> top(n, 0.0);
  std::vector<long> owner(n, -1);
  std::map<long, std::pair<int, std::vector<int>>> kept;  // clique index -> number of nodes that chose it, members
  std::vector<int> c;
  long total = 0, v = -1;
  auto finish = [&] {
    double w = 0;
    for (size_t a = 0; a < c.size(); ++a)
      for (size_t b = a + 1; b < c.size(); ++b) w += W[c[a] * n + c[b]];
    int users = 0;
    for (int x : c)
      if (w > top[x]) {
        if (owner[x] >= 0 && --kept[owner[x]].first == 0) kept.erase(owner[x]);
        top[x] = w, owner[x] = total, ++users;
      }
    if (users) kept[total] = {users, c};
    ++total;
    c.clear();
  };
  static char buf[1 << 20];
  for (size_t got; (got = fread(buf, 1, sizeof buf, stdin)) > 0;)
    for (size_t k = 0; k < got; ++k) {
      const char ch = buf[k];
      if (ch >= '0' && ch <= '9') {
        v = (v < 0 ? 0 : v * 10) + (ch - '0');
        continue;
      }
      if (v >= n) return 2;
      if (v >= 0) c.push_back(static_cast<int>(v)), v = -1;
      if (ch == '\n' && !c.empty()) finish();
    }
  if (v >= 0 || !c.empty()) return 3;  // truncated input
  printf("%ld\n", total);
  for (auto& k : kept) {
    for (int x : k.second.second) printf("%d ", x);
    printf("\n");
  }
}
