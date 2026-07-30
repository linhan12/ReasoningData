import random
from graph import * 
import itertools
import string

SCENE = ["real", "geometric"]
# scenes
REAL_WORLD = ["indoor", "supermarket", "desk", "industry"]
INDOOR_SCENE_CATEGORY = [
    "kitchen",
    "dining_table",
    "office_desk",
    "living_room",
    "bedroom",
    "bathroom",
    "workshop",
    "storage_room",
    "classroom",
    "supermarket",
]
OUTDOOR_SCENE_CATEGORY = [
    "street_side",
    "park",
    "playground",
    "parking_lot",
    "camping_site",
    "construction_site",
    "sports_field",
    # "outdoor_market"
]
GEOMETRY = ["simple_shapes", "mixed_shapes"]
# viewpoint 
DISTANCE = ["far", "medium", "close"]
ANGLE = ["front", "side", "top", "bird-eye"]

GEOMETRIC_NODE_CATEGORY = [
    # Geometric primitives
    "cube", "sphere", "cylinder", "cone", "pyramid",
     "torus",
    # "prism",
    # Extended solids
    # "hollow cube", "hollow cylinder",
    # "double cone", "truncated pyramid",
    # "ring",
    # "gear",
]

REAL_NODE_CATEGORY_MAP = {
        # =========================
    # Indoor scenes
    # =========================
    "kitchen": [
        "apple", "banana", "orange", "lemon",
        "bottle", "cup", "mug",
        "plate", "bowl", "fork", "knife", "spoon",
        "pan", "pot", "lid", "kettle",
        "jar", "tray", "box"
    ],

    "dining_table": [
        "plate", "bowl", "cup", "mug",
        "fork", "knife", "spoon",
        "bottle", "apple", "banana",
        "book", "tray", "vase"
    ],

    "office_desk": [
        "keyboard", "mouse",
        "notebook", "folder", "book",
        "pen", "marker", "eraser",
        "scissors", "tape",
        "lamp", "clock", "box"
    ],

    "living_room": [
        "book", "lamp", "vase",
        "pillow", "cushion",
        "clock", "tray", "basket"
    ],

    "bedroom": [
        "lamp", "book",
        "pillow", "cushion",
        "clock", "box", "basket"
    ],

    "bathroom": [
        "bottle", "cup",
        "tray", "box", "jar"
    ],

    "workshop": [
        "gear", "scissors",
        "box", "bucket", "tray",
        "lamp"
    ],

    "storage_room": [
        "box", "basket", "bucket",
        "tray", "jar"
    ],

    "classroom": [
        "book", "notebook",
        "pen", "marker", "eraser",
        "scissors",
        "folder", "box", "clock"
    ],

    "supermarket": [
        "apple", "banana", "orange", "lemon",
        "bottle", "jar",
        "box", "basket", "tray"
    ],

    # =========================
    # Outdoor scenes
    # =========================
    "street_side": [
        "bottle", "cup",
        "box", "bucket"
    ],

    "park": [
        "apple", "banana",
        "bottle", "cup",
        "book", "basket"
    ],

    "playground": [
        "bottle", "cup"
    ],

    "parking_lot": [
        "bucket", "box"
    ],

    "camping_site": [
        "bottle", "cup",
        "bucket", "box",
        "tray"
    ],

    "construction_site": [
        "bucket", "box",
        "gear"
    ],

    "sports_field": [
        "bottle", "cup"
    ],
}


REAL_NODE_CATEGORY = [
    "ring", "gear",
     # Everyday objects
    "apple", "banana", "orange", "peach", "blueberry", "strawberry", "pineapple",
    "bottle", "cup", "mug",
    "plate", "book", "box", "chair", "pen",

    # Containers
    "bowl", "basket", "box", "jar", "bucket", "tray", "drawer"

]
REAL_NODE_CATEGORY_v2 = [
    "ring", "gear",
     # Everyday objects
    "apple", "banana", "orange", "peach", "blueberry", "strawberry","lemon", "pineapple",
    "bottle", "cup", "mug",
    "plate", "book", "box", "chair", "pen",
    # 办公用品
    "keyboard", "mouse",
    "notebook", "folder",
    "eraser", "marker",
    "scissors", "tape",
    # 厨房用品
    "fork", "knife", "spoon",
    "pan", "pot", "lid",
    "kettle",
    # 家具
    "stool", "bench",
    "lamp", "vase",
    "pillow", "cushion",
    "clock",
    # Containers
    "bowl", "basket", "box", "jar", "bucket", "tray", "drawer"
]
NON_RIGID_CATEGORY = [
    "cloth", "rope", "cable", "paper", "sheet",
    "ribbon", "hose", "wire", "plastic strip", "rod", "tube"
]

# NODE_CATEGORY = [
#     # Geometric primitives
#     "cube", "sphere", "cylinder", "cone", "pyramid",
#     "cuboid", "prism", "torus",

#     # Extended solids
#     "hollow cube", "hollow cylinder",
#     "double cone", "truncated pyramid",
#     "ring", "gear",

#     # Everyday objects
#     "apple", "banana", "orange",
#     "bottle", "cup", "mug",
#     "plate", "book", "box", "chair", "pen",

#     # Containers
#     "bowl", "basket", "box", "jar", "bucket", "tray", "drawer"

#     # Fine-grained variants
#     # "short cylinder", "tall cylinder",
#     # "thin rod", "thick rod", "flat disk"
# ]
COLOR = ["red", "yellow", "blue", "green", "black", "white", "grey", "pink", "brown", "none"]
GRAN_LEVEL = ["coarse", "mid", "fine"]
GRAN_CRITERIA = ["category", "color", "size", "orientation", "pattern", "texture", "part"]

OCC_DEGREE = ["none", "partial", "heavy"]
OCC_SOURCE = ["object-object", "object-environment"]
OCC_TRANSPARENCY = ["low transparency", "medium transparency", "high transparency"]

ROTA_ANGLE = [0, 30, 45, 60, 90, 180]
ROTA_AXIS = ["x", "y", "z"]

FLIP_TYPE = ["none", "horizontal", "vertical"]

DEFO_TYPE = ["none", "bent", "folded", "twisted", "rolled"]
DEFO_DEGREE = ["slight", "moderate", "severe"]
DEFORMATION_COMPATIBILITY = {
            "cloth":["folded", "rolled"],
            "rope": ["twisted", "bent"],
            "cable": ["twisted", "bent"],
            "paper": ["folded", "bent"],
            "sheet": ["folded", "bent"],
            "ribbon": ["twisted", "rolled"],
            "hose": ["bent"],
            "wire": ["bent", "twisted"],
            "plastic strip": ["bent"],
            "rod": ["bent"],
            "tube": ["bent"]
        }

LAY_TYPE = ["grid", "row", "column", "circular", "random"]
LAY_DENSITY = ["sparse", "medium", "dense"]

SCALE_SIZE = ["small", "medium", "large"]

EDGE_RELATION = [ "occludes", "left-of", "right-of", "in-front-of", "behind", "aligned", ]
GRAPH_EDGE_RELATION = ["connect", "directly connect"]


def generate_global(scene=None):
    subtype = None
    distance = None 
    angle = None 
    
    
    if scene is None:
        scene = random.choice(SCENE)
        print(f"scene:{scene}")
    if scene == "real":
        subtype = random.choice(INDOOR_SCENE_CATEGORY + OUTDOOR_SCENE_CATEGORY)
        distance = random.choice(DISTANCE)
        angle = random.choice(ANGLE)
    
    elif scene == "geometric":
        subtype = random.choice(GEOMETRY)  
        print(f"subtype:{subtype}")
        distance = random.choice(DISTANCE)
        angle = random.choice(ANGLE)
    
        
    global_spec = GlobalSpec(
                    scene=Scene(type=scene, subtype=subtype),
                    view=View(distance=distance, angle=angle)
                )
    return global_spec




def duplicate_node(count, ori_node):
    new_nodes = []
    for i in range(count):
        nnid = int(ori_node.node_id.split("_")[1])
        node_id = f"obj_{nnid + i + 1}"
        new_node = NodeSpec(
            node_id = node_id,
            category = ori_node.category,
            color = ori_node.color,
            transformation = ori_node.transformation,
            # granularity = ori_node.granularity,
            occlusion = ori_node.occlusion
        )
        new_nodes.append(new_node)

    return new_nodes

def generate_random_color(colorless = True):
    
    color = random.choice(COLOR)
    if not colorless:
        while color is None or color == "white" or color == "none":
            color = random.choice(COLOR)
    # color = random.choice([0,1])
    if color == "none":
        color = None    
    return color 

def generate_random_rotation():
    angle = random.choice(ROTA_ANGLE)
    axis = random.choice(ROTA_AXIS)
    rotation = Rotation(
        angle = angle,
        axis = axis
    )
    return rotation

def generate_random_flip():
    flip_type = random.choice(FLIP_TYPE)
    flip = Flip(type =flip_type)
    return flip

def generate_random_scale():
    size = random.choice(SCALE_SIZE)
    # no ratio with higher probability
    ratio = random.choices([0,1], weights = [0.7, 0.3], k=1)[0]
    if ratio == 0:
        ratio = None
    else:
        ratio = random.random()
    scale = Scale(
        size = size,
        ratio =ratio
    )
    return scale

def generate_random_deformation():
    defo_type = random.choice(DEFO_TYPE)
    degree = random.choice([0,1])
    if degree:
        degree = random.choice(DEFO_DEGREE)
    else:
        degree = None
    
    deformation = Deformation(
        type = defo_type,
        degree = degree
    )
    return deformation


def generate_random_transformation(rigid, category):
    rotation = generate_random_rotation()
    flip = generate_random_flip()
    scale = generate_random_scale()
    if not rigid:
        deformation = random.choice([0,1])
        if deformation:
            deformation = generate_random_deformation()
            if deformation not in DEFORMATION_COMPATIBILITY[category]:
                deformation = None
        else:
            deformation = None
    else:
        deformation = None
    # layout = random.choice([0,1])
    # if layout:
    #     layout = generate_random_layout()
    # else:
    #     layout = None
    if category in GEOMETRIC_NODE_CATEGORY:
        flip = None
        rotation = None
        scale = None
    if category in REAL_NODE_CATEGORY_v2:
        flip = None
        scale = None
    if category == "node":
        flip = None
        rotation = None
        
    transformation = Transformation(
        rotation = rotation, 
        flip = flip,
        scale = scale,
        deformation = deformation,
        # layout = layout
    )
    return transformation


# def generate_random_granularity():
#     level = random.choice[GRAN_LEVEL]
def generate_random_occlusion():
   
    degree = random.choice(OCC_DEGREE)
    
    # source = random.choice([0,1])
    # if source:
    #     source = random.choice(OCC_SOURCE)
    # else:
    #     source = None
        
    # transparency = random.choice([0,1])
    # if transparency:
    #     transparency = random.choice(OCC_TRANSPARENCY)
    # else:
    #     transparency = None
    occlusion = Occlusion(
        degree = degree,
        # source = source,
        # transparency = transparency
    )
    return occlusion

def generate_random():
    # generate the random integer in [1, 50] which represents the total_count
    population = list(range(1, 51))
    # the weights is only feasible when start, dest are [1,50]
    weights = [(51-x)/1275 for x in population]
    result = random.choices(population, weights=weights, k=1)[0]
    print(f"choose x:{result}")
    return result

def generate_randomint(start, dest):
     # f(x) = coefficient*(start+dest-x), sum[f(x)] = 1
    if start == dest:
         return start
    population = list(range(start,dest+1))
    coefficient = 2/((start+dest)*(dest-start+1))
    weights = [coefficient*(start+dest-x) for x in population]
    result = random.choices(population, weights=weights, k=1)[0]
    print(f"random choose x={result} from [{start},{dest}]")
    return result



def generate_nodes(total_count, scene, subscene, fixed_color = None):
    # scene: "real", "geometric"
    # total_count: the total number of nodes generated
    # return: nodes: dict[str, NodeSpec], count_specs: list[CountSpec]
    nodes = dict()
    count_specs = []
    i = 1
    rest_count = total_count
    fixed_category = False
    if scene == "geometric" or scene == "geometric_multiply":
        category_list = GEOMETRIC_NODE_CATEGORY
    elif scene == "real":
        if subscene is not None:
            category_list = REAL_NODE_CATEGORY_MAP[subscene]
        else:
            category_list = REAL_NODE_CATEGORY_v2 + NON_RIGID_CATEGORY
    elif scene == "graph_diagram":
        category_list = ["node"]
        # 这里设置不超过26个，因为最多只有26个字母
        total_count = min(total_count, 26)
    labels = list(string.ascii_uppercase[:26])
    # if total_count>20，then generate multiple objects with identical categories to decrease the generation difficulty
    if total_count > 30 or scene == "geometric_multiply":
        
        fixed_category = random.choice(category_list)
        print(f"fixed_category:{fixed_category}")
        
    while i <= total_count:
        if scene == "graph_diagram":
            node_id = labels[i-1]
        else:
            node_id = f"obj_{i}"
        rigid = True
        if fixed_category:
            category = fixed_category
        else: 
            
            category = random.choice(category_list)
        if category in NON_RIGID_CATEGORY:
            rigid = False
        # description is None initially
        # the below is optional
        transformation = random.choice([0,1])
        if transformation == 0:
            transformation = None
        else:
            transformation = generate_random_transformation(rigid, category)
        # granularity = generate_random_granularity()
        occlusion = random.choice([0,1])
        if occlusion == 0:
            occlusion = None
        else:
            occlusion = generate_random_occlusion()
        if category == "node":
            occlusion = None
        
        if fixed_color is None:
            # for real, geometric
            color = generate_random_color()
            if scene == "geometric":
                while color is None:
                    color = generate_random_color()
            if color:
                # define specific  or no color for fruits
                if category == "apple":
                    color = random.choice(["red", "green"])
                
                elif category in ["banana", "orange", "peach", "blueberry", "cherry", "strawberry"]:
                    color = f"natural {category} color"
        else:
            print(f"fixed color in generate node!!!!")
            # for graph_diagram
            color = fixed_color
            
        node = NodeSpec(
            node_id = node_id,
            category = category,
            rigid = rigid,
            color = color,
            transformation = transformation,
            # granularity = granularity,
            occlusion = occlusion
        )
        nodes[node_id] = node
        rest_count -= 1
        if rest_count > 0:
            dup_count = random.choice([0,1])
            
        else:
            dup_count = 0
        if scene == "graph_diagram":
            dup_count = 0
        
        if dup_count:
            count = generate_randomint(1,rest_count)
            # here we set max_count to decrease the totally identical objects to increase diversity.
            max_count = 5
            count = min(count, max_count)
            duplicated_nodes = duplicate_node(count-1, node) # except the already generated node
            for each in duplicated_nodes:
                nodes[each.node_id] = each
            # nodes += duplicated_nodes
        else:
            count = 1
        count_spec = CountSpec(
            target_filter = {"color": color, "category": category},
            count = count
        )     
        rest_count -= (count-1)
        i += count
        print(f"i = {i} for next node, in this iter generate {count} nodes, total {len(nodes)} nodes, rest_count = {rest_count}")
        count_specs.append(count_spec)

    new_count_specs = merge_count_specs(count_specs)
    return nodes, new_count_specs

def generate_random_layout():
    layout_type = random.choice(LAY_TYPE)
    density = random.choice(LAY_DENSITY)
    layout = Layout(
        type = layout_type,
        density = density
    )
    return layout


def generate_edges(nodes: Dict[str, NodeSpec], scene: str="", fixed_color:Optional[str] = None, fixed_relation:Optional[str] = None) -> list[EdgeSpec]:
    # when nodes num == 1, no edge!!!!!
    edges = []
    nodes_ids = [n for n in nodes.keys()]
    node_num = len(nodes_ids)
    if node_num == 1:
        return None
    max_edges = int(node_num*(node_num-1)//2)
    edges_upperbound = generate_randomint(1, max_edges)
    print(f"edges_upperbound: {edges_upperbound}")
    all_edges = itertools.combinations(nodes_ids, 2)
    threshold = 0.7
    relation_list = EDGE_RELATION
    if scene == "graph_diagram":
        threshold = 0.6
        # relation_list = GRAPH_EDGE_RELATION
    
    for each_edge in all_edges:
        toss = random.random()
        if toss > threshold:
            # build an edge
            if scene == "graph_diagram":
                relation = fixed_relation
            else:
                relation = random.choice(relation_list)
            source_id = random.choice(each_edge)
            target_id = each_edge[0] if each_edge[0] != source_id else each_edge[1]
            edge = EdgeSpec(
                source = source_id,
                target = target_id,
                relation = relation,
                color = fixed_color,
            )
            edges.append(edge)
        else:
            continue
    if scene == "graph_diagram":
        edges_upperbound = 20
        
        # return edges
    if len(edges) > edges_upperbound:
        edges = random.sample(edges, edges_upperbound)
        
    return edges
   
def random_group_members(node_ids: list[str], max_size:int=None)-> list[str]:
    if max_size is None:
        max_size = len(node_ids)
    group_size = random.randint(2, max_size)
    
    return random.sample(node_ids, group_size)
    

def random_groups(node_ids: list[str], max_groups: int = 2):
    num_groups = random.randint(1, max_groups)
    groups = []

    remaining_ids = set(node_ids)

    for _ in range(num_groups):
        if len(remaining_ids) < 2:
            break
        # members = random.sample(list(remaining), random.randint(2, len(remaining)))
        
        members = random_group_members(list(remaining_ids))
        if len(members) == len(node_ids):
           groups.append(
            GroupSpec(
                # layout=random_layout(),
                layout = generate_random_layout(),
            )
        ) 
        else:
            groups.append(
                GroupSpec(
                    # layout=random_layout(),
                    layout = generate_random_layout(),
                    member_ids=members
                )
            )
        
        remaining_ids -= set(members)

    return groups
    

def generate_graph(scene = None, nr = None, nc = None):
    global_spec = generate_global(scene)
    # random # of nodes
    if nr is None and nc is None:
        total_nodes_num = generate_random()
    else:
        assert scene == "geometric_multiply", f"Error scene {scene} and nr and nc in generate_graph function!!!"
        total_nodes_num = nr * nc
    fixed_edge = ""
    edge_color = None
    print(f"scene in generate_graph:{scene}")
    if scene == "geometric_multiply":
        node_color = generate_random_color(colorless=False)
        print(f"yes !!! is geometric_multiply, node_color fixed:{node_color}")
    elif scene == "graph_diagram":
        fixed_edge = random.choice(GRAPH_EDGE_RELATION)
        node_color = None
    else:
        node_color = None
        
    nodes, countspec = generate_nodes(total_nodes_num, global_spec.scene.type, global_spec.scene.subtype, fixed_color=node_color)
    # if nodes_num ==1, then edges is None
    edges = generate_edges(nodes, scene = scene, fixed_color= edge_color, fixed_relation = fixed_edge)
    
    node_ids = [n for n in nodes.keys()]
    # assume we just generate one or two groups
    groups = random_groups(node_ids)
    graph = GraphSpec(
        global_spec = global_spec,
        nodes = nodes,
        groups = groups,
        edges = edges,
        count_spec = countspec
    )
    return graph

if __name__ == "__main__":
    graph = generate_graph()
        
        