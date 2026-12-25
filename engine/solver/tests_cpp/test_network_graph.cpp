#include "types/network_graph.h"

#include <iostream>
#include <string>
#include <utility>

namespace {
struct Node { int value = 0; };
struct Branch { std::string key; bool enabled = true; };
using TestGraph = NetworkGraph<Node, Branch>;

void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
}

int main() {
    TestGraph g(3);
    check(g.vertices() == std::vector<Vertex>{0, 1, 2}, "initial vertex order");
    const auto a = g.addEdge(2, 0, {"reverse"});
    const auto b = g.addEdge(0, 2, {"parallel-1"});
    const auto c = g.addEdge(1, 1, {"self"});
    const auto d = g.addEdge(0, 2, {"parallel-2", false});
    check(g.edges() == std::vector<Edge>{b, d, c, a}, "source-grouped insertion order");
    check(g.outEdges(0) == std::vector<Edge>{b, d}, "parallel edge identity and order");
    check(g.source(c) == 1 && g.target(c) == 1, "self loop");
    check(g.source(a) == 2 && g.target(a) == 0, "direction");
    check(g.findEdge(0, 2) == b && !g.findEdge(2, 1), "first matching edge / absent");
    check(!g[d].enabled && g[d].key == "parallel-2", "disabled branch retained");

    // IDs survive reallocations and a graph copy; mutation in the copy is isolated.
    for (int i = 0; i < 128; ++i) {
        const auto v = g.addVertex({i});
        g.addEdge(v, 0, {"extra"});
    }
    check(g[b].key == "parallel-1" && g[d].key == "parallel-2", "stable edge IDs");
    check(g.vertexCount() == 131 && g.edgeCount() == 132, "counts");
    check(g.edges()[0] == b && g.edges()[1] == d && g.edges()[2] == c, "rebuild order");
    TestGraph copy = g;
    copy[d].enabled = true;
    copy[0].value = 99;
    check(copy.edges() == g.edges() && copy.source(c) == g.source(c), "copy topology");
    check(!g[d].enabled && g[0].value == 0, "independent properties");
    auto moved = std::move(copy);
    check(moved[d].enabled && moved[0].value == 99, "move topology and properties");
    const auto inserted = g.addEdge(0, 0, {"late"});
    check(g.edges()[2] == inserted && g.edges()[3] == c, "late source-local insertion");
    auto dirtyCopy = g;
    const auto extra = dirtyCopy.addEdge(1, 2, {"late-copy"});
    check(dirtyCopy.edges()[4] == extra && g.edgeCount() + 1 == dirtyCopy.edgeCount(), "copy then append");
    bool rejected = false;
    try { g.addEdge(0, g.vertexCount()); }
    catch (const std::out_of_range&) { rejected = true; }
    check(rejected, "invalid endpoint");

    g = TestGraph{};
    check(g.edges().empty() && g.vertices().empty(), "empty after reset");
    const auto v = g.addVertex();
    const auto e = g.addEdge(v, v, {"rebuilt"});
    check(g.vertices() == std::vector<Vertex>{0} && g.edges() == std::vector<Edge>{e}
          && g[e].key == "rebuilt", "new topology after reset");
    std::cout << "network graph order, IDs, properties, copy and rebuild passed\n";
}
