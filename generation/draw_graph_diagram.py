import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from io import BytesIO
from PIL import Image
import numpy as np
import random
import math

def analyze_graph_structure(G):
    n = G.number_of_nodes()
    m = G.number_of_edges()

    degrees = np.array([d for _, d in G.degree()])
    max_deg = degrees.max() if n > 0 else 0
    zero_deg_num = sum([each==0 for each in degrees])
    if n > 1:
        density = 2 * m / (n * (n - 1))
    else:
        density = 0
    # 度的变异系数（Coefficient of Variation）
    # 衡量度分布的离散程度
    # 公式：标准差 / 平均值
    # +1e-6 避免除零错误
    deg_cv = degrees.std() / (degrees.mean() + 1e-6)
    # deg_cv = 0, 所有节点度相似
    # deg_cv = 1, 中等离散程度
    # deg_cv > 1, 度分布不均匀，有中心节点
    # deg_cv >>1, 星型图或极端不均匀

    # 连通分量
    components = list(nx.weakly_connected_components(G)) \
        if G.is_directed() else list(nx.connected_components(G))

    return {
        "n": n,
        "m": m,
        "max_degree": max_deg,
        "zero_degree_num": zero_deg_num,
        "degree_cv": deg_cv,
        "n_components": len(components),
        "components": components,
        "density": density
    }
    
def layout_components(G, structure, pos_idx, seed=None):
    layouts = {}
    offset_x = 0.0
    layout_type = []
    for comp in structure["components"]:
        sub = G.subgraph(comp)
        pos_sub, layout = adaptive_single_layout(sub, structure, pos_idx,seed)
        layout_type.append(layout)
        # 平移每个 component，x轴方向平移
        xs = [p[0] for p in pos_sub.values()]
        width = max(xs) - min(xs) + 0.5

        for k in pos_sub:
            layouts[k] = (pos_sub[k][0] + offset_x, pos_sub[k][1])

        offset_x += width
    layout_type = "_".join(layout_type)
    return layouts, layout_type

# def adaptive_single_layout(G, structure, seed=None):
#     n = G.number_of_nodes()

#     hub_ratio = structure["max_degree"] / max(1, n)
#     zero_deg_num = structure["zero_degree_num"]
#     density = structure["density"]
#     print(f"hub_ratio:{hub_ratio}")
#     print(f"seed in layout:{seed}")
#     if zero_deg_num > 1:
#         print("adaptive 0")
#         k = max(1.0, 2.5 - 0.05 * n)
#         pos = nx.spring_layout(G, k=k, seed=seed)
#         layout_type = "spring"
#     elif hub_ratio > 0.5:
#         print("adaptive 1")
#         # 星型 / hub-heavy
#         pos = nx.shell_layout(G)
#         layout_type = "shell"
#     elif structure["degree_cv"] > 1.2:
#         print("adaptive 2")
#         # 度极不均匀
#         pos = nx.spring_layout(G, k=2.5, iterations=200, seed=seed)
#         layout_type = "spring"
#     else:
#         print("adaptive 3")
#         # 常规
#         k = max(0.8, 2.2 - 0.04 * n)
#         pos = nx.spring_layout(G, k=k, seed=seed)
#         layout_type = "spring"
#     return pos, layout_type
def _adaptive_k(n, degree_cv, density):
    base = 1.0 / np.sqrt(n)
    cv_factor = min(degree_cv, 3.0)
    density_factor = max(0.6, 1.4 - density)
    return base * cv_factor * density_factor * 4

def adaptive_single_layout(G, structure, pos_idx, seed=None):
    n = G.number_of_nodes()

    hub_ratio = structure["max_degree"] / max(1, n)
    zero_deg_num = structure["zero_degree_num"]
    density = structure["density"]
    degree_cv = structure["degree_cv"]
    # ---- Case 0: 极端 hub ----
    # if zero_deg_num > 1:
    match pos_idx:
        case 0:
            k = max(1.0, 2.5 - 0.05 * n)
            pos = nx.spring_layout(G, k=k, seed=seed)
            return pos, "normal_spring"
    # ---- Case 1: 极端 hub ----
    # if hub_ratio > 0.6:
        case 1:
            hub = max(G.degree, key=lambda x: x[1])[0]
            others = [n for n in G.nodes() if n != hub]

            pos = nx.shell_layout(
                G,
                nlist=[[hub], others],
                scale=2.0,
                rotate=random.uniform(0, 2 * math.pi),
            )
            return pos, "shell_hub"
        
    # ---- Case 2: 度极不均匀（非 star）----
    # ⭐ 你问的 adaptive 2 就在这里
    # if degree_cv > 1.2:
        case 2:
            k = _adaptive_k(n, degree_cv, density)
            pos = nx.spring_layout(
                G,
                k=k,
                iterations=300,
                seed=seed
            )
            return pos, "spring_degree_heterogeneous"
    # ---- Case 3: 稠密但无中心 ----
    # if density > 0.35 and hub_ratio < 0.3:
        case 3:
            k = 1.8 + 2.2 * density
            pos = nx.spring_layout(
                G,
                k=k,
                iterations=300,
                seed=seed
            )
            return pos, "repulsive_spring"

    # ---- Case 4: 中度 hub ----
    # if hub_ratio > 0.3:
        case 4:
            pos = nx.spring_layout(
                G,
                k=2.5,
                iterations=200,
                seed=seed
            )
            return pos, "strong_spring"

    # ---- Default ----
        case 5:
            k = max(0.8, 2.2 - 0.04 * G.number_of_nodes())
            pos = nx.spring_layout(G, k=k, seed=seed)
            return pos, "normal_spring"
        case 6:
            pos = nx.random_layout(G, seed=seed)
            return pos, "random"
        
def local_repulsion(pos, min_dist=0.08, strength=0.02):
    # 基于局部排斥力的节点位置优化算法，主要用于图布局中避免节点重叠。
    # 通过模拟节点间的排斥力，让距离太近的节点互相推开，确保节点之间保持最小距离。
    # pos: 字典，{节点ID: (x, y)} 坐标
    # min_dist: 最小允许距离，小于这个距离的节点会互相排斥
    # strength: 排斥力强度，控制节点移动的幅度
    
    nodes = list(pos.keys())

    for _ in range(10):
        for i in range(len(nodes)):
            x1, y1 = pos[nodes[i]]
            dx, dy = 0.0, 0.0

            for j in range(len(nodes)):
                if i == j:
                    continue
                x2, y2 = pos[nodes[j]]
                # 计算欧几里得距离
                d = math.hypot(x1 - x2, y1 - y2)

                if d < min_dist:
                    # 计算单位方向向量（从节点j指向节点i）
                    fx = (x1 - x2) / (d + 1e-6)
                    fy = (y1 - y2) / (d + 1e-6)
                    # 累加排斥力
                    dx += fx * strength
                    dy += fy * strength
            # 更新节点位置
            pos[nodes[i]] = (x1 + dx, y1 + dy)
    return pos


class AdaptiveLayoutController:
    def __init__(self, seed=None):
        self.seed = seed

    def layout(self, G, pos_idx):
        structure = analyze_graph_structure(G)
        print(f"seed:{self.seed}")
        if structure["zero_degree_num"] > 1:
            pos, layout_type = adaptive_single_layout(G, structure, pos_idx, self.seed)
        elif structure["n_components"] > 1:
            pos, layout_type = layout_components(G, structure, pos_idx, self.seed)
        else:
            pos, layout_type = adaptive_single_layout(G, structure, pos_idx, self.seed)
            
        pos = local_repulsion(pos)
        self.seed += 1
        return self.normalize(pos), layout_type
        
    @staticmethod
    def normalize(pos):
        xs = [p[0] for p in pos.values()]
        ys = [p[1] for p in pos.values()]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)

        scale = max(max_x - min_x, max_y - min_y)
        for k in pos:
            pos[k] = (
                (pos[k][0] - min_x) / scale,
                (pos[k][1] - min_y) / scale,
            )
        return pos

class GraphStyleController:
    def __init__(
        self,
        base_node_size=1200,
        min_node_size=800,
        max_node_size=1400,
        min_arrow_size=10,
        max_arrow_size=25,
        base_edge_width=2.8,
    ):
        self.base_node_size = base_node_size
        self.min_node_size = min_node_size
        self.max_node_size = max_node_size
        self.min_arrow_size = min_arrow_size
        self.max_arrow_size = max_arrow_size
        self.base_edge_width = base_edge_width

    @staticmethod
    def min_node_distance(pos):
        nodes = list(pos.keys())
        min_d = float("inf")
        for i in range(len(nodes)):
            x1, y1 = pos[nodes[i]]
            for j in range(i + 1, len(nodes)):
                x2, y2 = pos[nodes[j]]
                d = math.hypot(x1 - x2, y1 - y2)
                min_d = min(min_d, d)
        return min_d if min_d != float("inf") else 1.0

    def node_size(self, n_nodes, min_dist):
        size = self.base_node_size / (1 + 0.06 * n_nodes)
        if min_dist < 0.12:
            size *= (min_dist / 0.12)
        return int(max(self.min_node_size, min(size, self.max_node_size)))

    def arrow_size(self, node_size):
        arrow = math.sqrt(node_size)
        return int(max(self.min_arrow_size, min(arrow, self.max_arrow_size)))

    def edge_width(self, n_nodes):
        return max(1.5, self.base_edge_width - 0.08 * n_nodes)

    def compute(self, G, pos):
        n = G.number_of_nodes()
        min_dist = self.min_node_distance(pos)

        node_size = self.node_size(n, min_dist)
        arrow_size = self.arrow_size(node_size)
        edge_width = self.edge_width(n)

        return {
            "node_size": node_size,
            "arrow_size": arrow_size,
            "edge_width": edge_width,
            "min_dist": min_dist,
        }
        

class GraphQualityFilter:
    def __init__(
        self,
        min_node_dist=0.1,
        min_score=0.6,
    ):
        self.min_node_dist = min_node_dist
        self.min_score = min_score

    def score(self, G, pos, min_dist):
        n = G.number_of_nodes()

        s_dist = min(1.0, min_dist / self.min_node_dist)
        s_n = math.exp(-0.04 * max(0, n - 15))

        return 0.7 * s_dist + 0.3 * s_n

    def accept(self, score):
        return score >= self.min_score

import itertools
def point_to_segment_distance(p, a, b):
    """Distance from point p to segment ab"""
    px, py = p
    ax, ay = a
    bx, by = b

    abx, aby = bx - ax, by - ay
    apx, apy = px - ax, py - ay
    ab_len2 = abx * abx + aby * aby

    if ab_len2 == 0:
        return math.hypot(px - ax, py - ay)

    t = max(0, min(1, (apx * abx + apy * aby) / ab_len2))
    proj_x = ax + t * abx
    proj_y = ay + t * aby

    return math.hypot(px - proj_x, py - proj_y)

def segment_distance(seg1, seg2):
    """Minimum distance between two line segments"""
    (a, b), (c, d) = seg1, seg2
    if len({a,b,c,d}) < 4:
        con = [n for n in list({a,b,c,d}) if [a,b,c,d].count(n) > 1][0]
        n1,n2 = {a,b,c,d} - {con}
        return min(
            point_to_segment_distance(n1, con, n2),
            point_to_segment_distance(n2, con, n1)
        )
    else:
        return min(
            point_to_segment_distance(a, c, d),
            point_to_segment_distance(b, c, d),
            point_to_segment_distance(c, a, b),
            point_to_segment_distance(d, a, b),
        )

def is_almost_colinear(a, b, c, d, angle_thresh_deg=8):
    """
    Check if segment ab and cd are almost colinear
    - compute the angle between two segment according to the cos_theta value.
    """
    def vec(p, q):
        return (q[0] - p[0], q[1] - p[1])
    if len({a,b,c,d}) < 4:
        con = [n for n in list({a,b,c,d}) if [a,b,c,d].count(n) > 1][0]
        n1,n2 = {a,b,c,d} - {con}
        v1 = vec(con, n1)
        v2 = vec(con, n2)
    else:
        v1 = vec(a, b)
        v2 = vec(c, d)

    dot = v1[0]*v2[0] + v1[1]*v2[1]
    norm1 = math.hypot(*v1)
    norm2 = math.hypot(*v2)

    if norm1 == 0 or norm2 == 0:
        return False

    cos_theta = dot / (norm1 * norm2)
    cos_theta = max(-1, min(1, cos_theta))

    if len({a,b,c,d}) < 4:
        angle = math.degrees(math.acos(cos_theta))
    else:
        angle = math.degrees(math.acos(abs(cos_theta)))
    return angle < angle_thresh_deg


def detect_edge_overlap(G, pos, dist_thresh=0.02, angle_thresh_deg=8):
    """
    Detect overlapping / ambiguous edges.
    
    Returns:
        overlaps: list of ((u,v),(x,y)) edge pairs
    """
    edges = list(G.edges())
    overlaps = []

    for (u, v), (x, y) in itertools.combinations(edges, 2):
        a, b = pos[u], pos[v]
        c, d = pos[x], pos[y]
        
        # 跳过共享端点（否则误报太多）

        # 1. 是否几乎共线
        if not is_almost_colinear(a, b, c, d, angle_thresh_deg):
            continue
        # 2. 线段距离是否足够近
        dist = segment_distance((a, b), (c, d))
        if dist < dist_thresh:
            print(f"dist:{dist}")
            overlaps.append(((u, v), (x, y)))
    print(f"edge_overlaps:{overlaps}")
    return overlaps

def detect_point_edge_overlap(G, pos, dist_thresh=0.02):
    edges = list(G.edges())
    nodes = list(G.nodes.keys())
    overlaps = []
    for n in nodes:
        for (u,v) in edges:
            if n == u or n == v:
                continue
            dist = point_to_segment_distance(pos[n], pos[u], pos[v])
            
            if dist < dist_thresh:
                print(dist)
                overlaps.append((n, u, v))
    print(f"edge_point_overlaps:{overlaps}")
    return overlaps

def point_to_point_distance(p, q):
    px, py = p
    qx, qy = q
    return math.hypot(px-qx, py-qy)

def detect_point_point_overlap(G, pos, dist_thresh=0.1):
    nodes = list(G.nodes.keys())
    overlaps = []
    for idx, n in enumerate(nodes):
        for j in range(idx+1,len(nodes)):
            m = nodes[j]
            if m == n:
                continue
            dist = point_to_point_distance(pos[n], pos[m])
            
            if dist < dist_thresh:
                print(dist)
                overlaps.append((n,m))
    print(f"overlaps:{overlaps}")
    return overlaps
    
class GraphImageGenerator:
    def __init__(
        self,
        image_size=512,
        dpi=100,
        seed=None,
    ):
        
        self.layout_controller = AdaptiveLayoutController(seed)
        # else:
        #     self.layout_controller = LayoutController(seed)
        # 
        self.style_controller = GraphStyleController()
        self.quality_filter = GraphQualityFilter()

        self.image_size = image_size
        self.dpi = dpi

    def draw(self, G, graph_type, pos, style, pos_idx):
        fig, ax = plt.subplots(
            # figsize=(self.image_size / self.dpi, self.image_size / self.dpi),
            figsize = (8,8),
            dpi=self.dpi
        )

        ax.axis("off")

        node_color_list = ['red', 'yellow', 'white', 'green', 'gray', 'blue', 'brown', 'pink']
        nc = random.choice(node_color_list)
        if nc == 'white':
            ec = 'black'
        else:
            ec = random.choice(['black', None])
        nx.draw_networkx_nodes(
            G, pos,
            node_size=style["node_size"],
            node_color=nc,
            edgecolors=ec, 
            linewidths=style["edge_width"],
            ax=ax
        )
        rad = random.choice([0.2, 0.25, 0.3, -0.2, -0.25, -0.3])
        
        # for rad in [0.1, 0.15, 0.2, 0.25, 0.3, -0.1, -0.15, -0.2, -0.25, -0.3]:
        cs = f"arc3, rad={rad}"
        if pos_idx == 1:
            cs = "arc3"
        try:
            if graph_type == "directed":
                nx.draw_networkx_edges(
                    G, pos,
                    arrows=True,
                    arrowstyle='->',
                    arrowsize=style["arrow_size"],
                    width=style["edge_width"],
                    node_size = style["node_size"],
                    connectionstyle=cs,
                    ax=ax
                )
            else:
                nx.draw_networkx_edges(
                    G, pos,
                    arrows=True,
                    width=style["edge_width"],
                    node_size = style["node_size"],
                    connectionstyle=cs,
                    ax=ax
                )
        except Exception as e:
            print(f"exception:{e}.\ngraph:{G}\npos:{pos}")
            return None
           
            
                

        font_weight_list = ['normal', 'bold']
        font_size_list = list(range(10, 20, 1))
        fs = random.choice(font_size_list)
        fw = random.choice(font_weight_list)
        if nc == 'white' or nc == 'yellow':
            fc = 'black'
        else:
            fc = random.choice(['white', 'black'])
        nx.draw_networkx_labels(G, pos, font_size=fs, 
                               font_weight=fw, 
                               font_color=fc, ax=ax)
        
        # nx.draw_networkx_labels(
        #     G, pos,
        #     font_size=10,
        #     font_color="white",
        #     ax=ax
        # )

        plt.tight_layout(pad=0)
        # plt.show()
        # # plt.close()
        # return True

        buf = BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)

        return Image.open(buf)


    def generate(self, G, pos_idx, graph_type = "undirected", max_retry=5):
        for _ in range(max_retry):
            print(f"pos_idx:{pos_idx}")
            pos, layout_type = self.layout_controller.layout(G, pos_idx)
            
            style = self.style_controller.compute(G, pos)
            
            o1 = detect_edge_overlap(G, pos)
            o2 = detect_point_edge_overlap(G, pos, dist_thresh=0.035)
            o3 = detect_point_point_overlap(G, pos)
            overlap_num = len(o1) + len(o2) + len(o3)
            
            score = self.quality_filter.score(
                G, pos, style["min_dist"]
            )

            if not self.quality_filter.accept(score):
                continue

            image = self.draw(G, graph_type, pos, style, pos_idx)
            if image is None:
                continue
            meta = {
                "n_nodes": G.number_of_nodes(),
                "n_edges": G.number_of_edges(),
                "min_dist": style["min_dist"],
                "score": score,
                "layout": layout_type,
                "overlap": overlap_num,
                "edge_overlap": len(o1),
                "point_edge_overlap": len(o2),
                "point_point_overlap": len(o3)
            }
            
            return image, meta

        return None, None
