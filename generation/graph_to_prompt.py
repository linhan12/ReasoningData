from graph import *
from collections import Counter
import random
SHAPE_SPEC = {
    "cube": {
        "name": "cubes",
        "extra": [
            "Each cube rests flat on one square face on the plane.",
            "All cubes have the same orientation, with edges aligned to the grid.",
            "All cubes have equal edge length."
        ]
    },

    "sphere": {
        "name": "spheres",
        "extra": [
            "All spheres are perfectly round and three-dimensional.",
            "All spheres rest on the plane at the same height.",
            "No sphere appears flattened or distorted."
        ]
    },

    "cylinder": {
        "name": "cylinders",
        "extra": [
            "Each cylinder stands upright on a circular base on the plane.",
            "All cylinders have the same height and radius.",
            "The cylindrical axis of every cylinder is vertical."
        ]
    },

    "cone": {
        "name": "cones",
        "extra": [
            "Each cone stands upright on a circular base on the plane.",
            "The tip of each cone points straight upward.",
            "All cones have the same height and base radius."
        ]
    },

    "pyramid": {
        "name": "pyramids",
        "extra": [
            "Each pyramid stands upright with its base flat on the plane.",
            "The apex of each pyramid points straight upward.",
            "All pyramids have the same base size and height."
        ]
    },

    "torus": {
        "name": "tori",
        "extra": [
            "Each torus lies flat on the plane like a ring.",
            "The central hole of each torus is clearly visible.",
            "All tori have the same inner and outer radius."
        ]
    }
}


def render_scene(scene: Optional[Scene]) -> str:
    if scene is None:
        return ""
    if scene.type == "real":
        subtype_map = {
            "indoor": "indoor environment",
            "desk": "desk scene",
            "supermarket": "supermarket interior",
            "street": "street scene",
            "industry": "industrial environment",
        }
        if scene.subtype:
            subtype = scene.subtype.replace("_", " ") if "_" in scene.subtype else scene.subtype
            return f"- A realistic {subtype} scene."
        else:
            return "- A realistic scene."

    elif scene.type == "geometric":
        subtype_map = {
            "simple_shapes": "simple geometric shapes",
            "mixed_shapes": "mixed geometric shapes",
            # "structured_layout": "a structured geometric layout",
        }
        if scene.subtype:
            return f"- A geometric scene with {subtype_map[scene.subtype]}."
        else:
            return "- A geometric scene."
    elif scene.type == "graph_diagram":
        return ""
    else:
        raise ValueError(f"Unknown scene type: {scene.type}")
        
def render_view(view: Optional[View]) -> str:
    if view is None:
        return ""
    if view.distance is None and view.angle is None:
        return ""
    distance_map = {
        "far": "distant",
        "medium": "medium-distance",
        "close": "close-up",
    }

    angle_map = {
        "front": "front view",
        "side": "side view",
        "top": "top-down view",
        "bird-eye": "bird's-eye view",
    }

    return f"- Rendered from a {distance_map[view.distance]} {angle_map[view.angle]}."
    
def global_to_text(global_spec: GlobalSpec) -> list[str]:
    # GlobalSpec → Scene + View
    scene = global_spec.scene
    view = global_spec.view
    scene_text = render_scene(scene)
    view_text = render_view(view)
    text = [scene_text, view_text]
    text = [each for each in text if each]
    return text

def rotation_to_text(rot:Rotation) -> Optional[str]:
    if rot is None:
        return None
    if not rot.is_applied():
        return None
    if rot.angle == 0:
        return None
    # z-axis can be omitted in 2D image
    if rot.axis == 'z':
        return f"rotated by {rot.angle} degrees"
    return f"rotated by {rot.angle} degress along the {rot.axis}-axis"
    
def flip_to_text(f:Flip) -> Optional[str]:
    if f is None:
        return None
    if not f.is_applied():
        return None
    return f"{f.type}ly flipped"

def scale_to_text(s:Scale) -> Optional[str]:

    if not s.is_applied():
        return None
    if s.ratio is not None:
        return f"scaled by a factor of {s.ratio}"
    return s.size

def deformation_to_text(d:Deformation) -> Optional[str]:
    # return example: slightly bent; moderately folded; severely twisted; rolled
    if d is None:
        return None
    if not d.is_applied():
        return None
    if d.degree:
        return f"{d.degree}ly {d.type}"
    return d.type

def transformation_to_text(t:Transformation) -> str:
    # [scale] → [deformation] → object → [rotation] → [flip]
    # example: a small, slightly bent cube, rotated by 45 degrees and horizontally flipped
    text = """"""
    
    # scale = scale_to_text(t.scale)
    # if scale:
    #     text += f"""- Scale: {scale}\n"""
        
    # rotation = rotation_to_text(t.rotation)
    # if rotation:
    #     text += f"""- Rotation: {rotation}\n"""
    
    flip = flip_to_text(t.flip)
    if flip:
        text += f"""- Flip: {flip}\n"""
    
        
    deformation = deformation_to_text(t.deformation)
    if deformation:
        text += f"""- Deformation: {deformation}\n"""
    
    # pre_obj = list(filter(None,[scale_to_text(t.scale), deformation_to_text(t.deformation)]))
    # post_obj = list(filter(None, [rotation_to_text(t.rotation), flip_to_text(t.flip)]))
    
    return text

def occlusion_to_text(o:Occlusion) -> Optional[str]:
    if not o.is_applied():
        return None
    parts = []
    parts.append(f"{o.degree}ly occluded")

def node_to_text_concise(count_specs: list[CountSpec]) -> list[str]:
    texts = []
    for each_count in count_specs:
        conditions = ''
        if not each_count:
            continue
        if each_count.target_filter['color'] is None or "natural" in each_count.target_filter['color']:
            conditions = each_count.target_filter['category']
        else:
            conditions = f"{each_count.target_filter['color']} {each_count.target_filter['category']}".strip()
        text = f"- {conditions}: exactly {each_count.count}"
        texts.append(text)
    return texts
            

def node_to_text(node: NodeSpec, followed: list[str] = []) -> str:
    # NodeSpec → Object descriptions（object-level）
    parts = []
    
    
    # 0. predicate
    if followed:
        predicate = "are"
        node_id = node.node_id + ', ' + ', '.join(followed)
    else:
        node_id = node.node_id
        predicate = "is a"
        
    # 1. occlurion
    occlusion = ""
    if node.occlusion is not None:
        occlusion = occlusion_to_text(node.occlusion)
    
    # 2. transformation
    # pre = ''
    # post = ''
    trans = ''
    if node.transformation is not None:
        trans = transformation_to_text(node.transformation)
        # rotation 
        
        # pre = ",".join(trans["pre"])
        # post = " and ".join(trans["post"])
    # 3. object identity
    obj = ''
    if node.color:
        obj += node.color + ' '
    obj += node.category
    # if followed:
    #     obj += "s"
    # if pre:
    #     obj = pre + ' ' + obj
    # if post:
    #     obj = obj + ', ' + post
        
    if not node_id.startswith("obj"):
        node_id = f"Node {node_id}"
    # 4. merge occlusion
    if occlusion:
        obj = f"{node_id} {predicate} {occlusion} {obj}."
    else:
        obj = f"{node_id} {predicate} {obj}."
    # node.description = obj
    obj_desc = f'''
{node_id}:
- Category: {node.category}
- Color: {node.color}'''
    if trans:
        obj_desc = f'''
{obj_desc}
{trans}'''
    if occlusion:
        obj_desc = f'''
{obj_desc}
- Occlusion: {occlusion}'''
    return obj_desc.strip()
   
        # if node.transformation.rotation.is_applied():
        #     parts.append(f"rotated by {node.transformation.rotation.angle} degrees")
        # if node.transformation.Flip.is_applied():
        #     parts.append("")
        # if node.transformation.scale.is_applied():
        #     if node.transformation.scale.ratio:
        #         parts.append("")
        # if node.transformation.deformation:
        #     parts.append(node.transformation.deformation.type)

    # if node.occlusion and node.occlusion.degree != "none":
    #     parts.append(f"{node.occlusion.degree}ly occluded")
    # text = f"{node_id} is a " + " ".join(parts)
    # node.description = text
    # # print(f"node_to_text:{text}")
    # return text
    
def render_inventory(nodes: Dict[str,NodeSpec]) -> str:
    counter = Counter(n.category for n in nodes.values())
    parts = [f"{v} {k}s" if v > 1 else f"{v} {k}" for k, v in counter.items()]
    return f"The scene contains {len(nodes)} objects:" + ", ".join(parts) + "."

def group_to_text(group: GroupSpec) -> Optional[str]:
    # GroupSpec → Layout 描述（集合级）
    # group neccessitate layout, members, group_id.
    if not group:
        return None
    layout = group.layout
    if group.member_ids is not None:
        members = ', '.join(group.member_ids)
        text = f"The objects {members} are arranged in a {layout.density} {layout.type} layout."
    else:
        text = f"The objects are arranged in a {layout.density} {layout.type} layout."
    return text

def edges_to_text(edges: List[EdgeSpec], node_map: Dict[str, NodeSpec]) -> List[str]:
    texts = []
    if edges is None:
        return []
    for e in edges:
        src = node_map[e.source]
        tgt = node_map[e.target]

        if e.relation == "occludes":
            # texts.append(
            #     f"The {src.color or ''} {src.category} occludes the {tgt.color or ''} {tgt.category}."
            # )
            texts.append(
                f"- The {e.source} occludes the {e.target}."
            )
        elif "-" in e.relation:
            # texts.append(
            #     f"The {src.category} is {e.relation.replace('-', ' ')} the {tgt.category}."
            # )
            texts.append(
                f"- The {e.source} is {e.relation.replace('-', ' ')} the {e.target}."
            )
        elif e.relation == "behind":
            # texts.append(
            #     f"The {src.category} is {e.relation} the {tgt.category}."
            # )
            texts.append(
                f"- The {e.source} is {e.relation} the {e.target}."
            )
        elif e.relation == "adjacent":
            # texts.append(
            #     f"The {src.category} is {e.relation} to the {tgt.category}."
            # )
            texts.append(
                f"- The {e.source} is {e.relation} to the {e.target}."
            )
            
    return texts

def graph_edges_to_text(edges: list[EdgeSpec]) -> list[str]:
    texts = []
    ifdirect = (edges[0].relation == "directly connect")
    for edge in edges:
        src = edge.source
        tgt = edge.target
        
        if not ifdirect:
            texts.append(f"- {src} is connected {tgt}")
        else:
            texts.append(f"- {src} point to {tgt}")
        
    return texts
        

def count_to_text(count_spec: Optional[CountSpec]) -> Optional[str]:
    if not count_spec:
        return None
    conditions = []
    # if count_spec.target_filter["color"]:
    #     conditions.append(f"the color is {count_spec.target_filter['color']}")
    # if count_spec.target_filter["category"]:
    #     conditions.append(f"the category is {count_spec.target_filter['category']}")
    if count_spec.target_filter['color'] is None or 'natural' in count_spec.target_filter['color']:
        conditions = count_spec.target_filter['category']
    else:
        conditions = f"{count_spec.target_filter['color']} {count_spec.target_filter['category']}".strip()

    return (
        f"- There are exactly {count_spec.count} {conditions}."
    )

def graph_to_text(graph: GraphSpec) -> str:
    lines = []
    total_node_num = len(graph.nodes)
    # Global
    g = graph.global_spec
    lines.append("Scene Descriptions:")
    lines += global_to_text(g)
    lines.append(
        "- No shadows, reflections, gradients, or lighting effects that alter colors."
    )
    lines.append(
        "- Uniform neutral background."
    )
    lines.append("\n")
    
    lines.append("GLOBAL COLOR RULES (HARD):")
    lines.append("- All colors must be pure, solid, and saturated.")
    lines.append("- Each object has exactly one uniform surface color.")
    lines.append("- No color bleeding between objects.")
    lines.append("- Colors must be visually distinct from each other.")
    lines.append("\n")
    
    lines.append("COLOR ASSIGNMENT HARD CONSTRAINTS:")
    lines.append("- Object colors are discrete categorical labels, not continuous tones.")
    lines.append("- Do NOT interpolate, average, blend, or soften colors.")
    lines.append("- Each object has its own independent color assignment.")
    lines.append("- Do not visually merge objects of the same color.")
    lines.append("\n")
    
    # Inventory
    lines.append("\nCounting Constraints:")
    lines.append(render_inventory(graph.nodes))
    count_text = [count_to_text(each_count) for each_count in graph.count_spec]
    if count_text:
        lines += count_text
        lines.append("\n")

    # Node details
    lines.append("\nObject Specification:")
    for node in graph.nodes.values():
        lines.append(node_to_text(node))
    lines.append("\n")
    # classify_nodes = dict()
    # i = 0
    # for obj, node in graph.nodes.items():
    #     find = False
    #     for k, v in classify_nodes:
    #         if node == graph.nodes[k]:
    #             classify_nodes[k].append(obj)
    #             find = True
    #             break
    #     if not find:
    #         classify_nodes[obj] = []
    # for head, items in classify_nodes.items():
    #     lines.append(node_to_text(graph.nodes[head], followed = items))
    #     # if items:
        #     for each in items:
        #         graph.nodes[each].description = 
            
    
    # for n in graph.nodes.values():
    #     lines.append(node_to_text(n))

    # Layout
    lines.append("\nLayout Description:")
    layout_text = [group_to_text(group) for group in graph.groups]
    if layout_text:
        lines += layout_text
        lines.append("\n")

    # Relations
    # node_map = {n.node_id: n for n in graph.nodes.}
    if len(graph.nodes) <= 10 and graph.edges is not None:
        lines.append("\nSpatial Relation:")
        lines.extend(edges_to_text(graph.edges, graph.nodes))
        lines.append("\n")

    
    # Count anchor
    # lines.append("\nCounting Specifications:")
    lines.append("Spatial and Visibility Constraints:")
    lines.append("- All objects are fully visible within the image boundaries.")
    lines.append("- Each object is spatially separated with clear empty space around it.")
    lines.append("- Do not group objects by color.")
    lines.append(f"- Sizes are adjusted so that all {total_node_num} objects fit comfortably in view.")
    lines.append("\n")
    
    lines.append("Model Behaviors Constraints:")
    lines.append("- Do not add objects, even if the scene feels empty.")
    lines.append("- Do not merge objects with identical attributes.")

    return "\n".join(lines)

def shape_spec_to_text(category, color):
    specs = []
    specs += ["- " + each for each in SHAPE_SPEC[category]["extra"]]
    specs.append(
        f"- All {SHAPE_SPEC[category]['name']} have the same small size, shape, orientation, and {color} color."
    )
    return specs

def layout_to_text(category, nc, nr):
    layouts = []
    total_num = nc * nr
    digit2word = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven"]
    nc_word = digit2word[nc-1]
    nr_word = digit2word[nr-1]
    plural = SHAPE_SPEC[category]['name']
    layouts.append(f"- All {total_num} {plural} are arranged in a perfect {nr} by {nc} squared grid layout.")
    layouts.append(f"- There are exactly {nr_word} horizontal rows.")
    layouts.append(f"- Each row contains exactly {nc_word} {plural}.")
    layouts.append(f"- There are exactly {nc_word} vertical columns.")
    layouts.append(f"- Each column contains exactly {nr_word} {plural}.")
    layouts.append(f"- All {plural} are placed on the same flat plane.")
    layouts.append(f"- All {plural} lie on a single horizontal surface.")
    layouts.append(f"- No {category} is above or below another.")
    return layouts

def graph_to_text_concise(graph: GraphSpec, nr: int=0, nc: int=0) -> str:
    lines = []
    total_node_num = len(graph.nodes)
    lines.append("Generate an image with the following strict constraints.\n\n")
    # Global
    g = graph.global_spec
    lines.append("Scene Descriptions:")
    if nr > 0 and nc > 0:   
        lines.append("- A geometric scene with simple geometric shapes.")
        toss = random.random()
        if toss >= 0.3:
            lines.append("- Rendered from a top-down front-facing view.")
        else:
            lines.append("- Rendered from a top-down view in a distance. ")
        
    else:
        lines += global_to_text(g)
    
    lines.append(
        "- Uniform neutral background."
    )
    lines.append("\n")
    
    lines.append("GLOBAL COLOR RULES (HARD):")
    lines.append("- All colors must be pure, solid, and saturated.")
    lines.append("- Each object has exactly one uniform surface color.")
    lines.append("- No color bleeding between objects.")
    lines.append("- No shadows, reflections, gradients, or lighting effects that alter colors.")
    lines.append("\n")
    
    lines.append("COLOR ASSIGNMENT HARD CONSTRAINTS:")
    lines.append("- Object colors are discrete categorical labels, not continuous tones.")
    lines.append("- Do NOT interpolate, average, blend, or soften colors.")
    lines.append("- Each object has its own independent color assignment.")
    lines.append("- Do not visually merge objects of the same color.")
    lines.append("\n")
    
    lines.append("Counting Constraints (HARD):")
    lines.append(f"- Exactly {total_node_num} visible objects.")
    lines.append("- No extra, missing, partial, occluded, or merged objects.")
    lines.append("\n")

    # Inventory
    # lines.append("\nCounting Constraints:")
    # lines.append(render_inventory(graph.nodes))
    # lines.append("\n")
    # Node details
    lines.append("Object Requirements:")
    lines += node_to_text_concise(graph.count_spec)
    lines.append("\n")
   
    if nr > 0 and nc > 0:
        node_category = graph.nodes['obj_1'].category
        node_color = graph.nodes['obj_1'].color
        shape_spec = shape_spec_to_text(node_category, node_color)
        lines.append("Shape Specification:")
        lines += shape_spec
        lines.append("\n")
        
        # Layout
        lines.append("\nLayout Description:")
        layout_desc = layout_to_text(node_category, nr, nc)
        lines += layout_desc
        lines.append("\n")
    # layout_text = [group_to_text(group) for group in graph.groups]
    # if layout_text:
    #     lines += layout_text
    # lines.append("\n")
   
    # Relations
    # node_map = {n.node_id: n for n in graph.nodes.}
    # if len(graph.nodes) <= 10:
    #     lines.append("\nSpatial Relation:")
    #     lines.extend(edges_to_text(graph.edges, graph.nodes))
    #     lines.append("\n")
    
    # Count anchor
    # count_text = [count_to_text(each_count) for each_count in graph.count_spec]
    # if count_text:
    #     lines.append("\nCounting Specifications:")
    #     lines += count_text
    #     lines.append("\n")
    
    lines.append("Spatial and Visibility Constraints:")
    lines.append("- All objects are fully visible within the image boundaries.")
    lines.append("- Each object is spatially separated with clear empty space around it.")
    lines.append("- Do not group objects by color.")
    lines.append(f"- Sizes are adjusted so that all {total_node_num} objects fit comfortably in view.")
    lines.append("\n")
    
    lines.append("Model Behaviors Constraints:")
    lines.append("- Do not add objects, even if the scene feels empty.")
    lines.append("- Do not merge objects with identical attributes.")
    
    return "\n".join(lines)


def graph_to_text_real_scene(graph: GraphSpec) -> str:
    lines = []
    total_node_num = len(graph.nodes)
    # Global
    g = graph.global_spec
    lines.append("Scene Descriptions:")
    lines += global_to_text(g)
    lines.append("\n")
    
    lines.append("GLOBAL RULES (HARD):")
    lines.append("- Photorealistic materials, but simplified shading and uniform lighting per object.")
    lines.append("- Minimize shadows, reflections, and color gradients.")
    lines.append("\n")
    
    lines.append("STYLE:")
    lines.append("- Photorealistic.")
    lines.append("- Real-world photograph.")
    lines.append("- Natural and unstyled appearance.")
    lines.append("\n")

    lines.append("CAMERA & IMAGE QUALITY:")
    lines.append("- Shot with a standard 35mm lens.")
    lines.append("- Natural depth of field.")
    lines.append("- Slight focus or motion imperfections.")
    lines.append("- Balanced, realistic exposure.")
    lines.append("- uneven natural lighting")
    lines.append("- minor visual noise")
    lines.append("- slight blur or grain")
    lines.append("\n")
    
    lines.append("PHYSICAL PLAUSIBILITY CONSTRAINTS (HARD):")
    lines.append("- All objects obey gravity and are fully supported.")
    lines.append("- All objects follow real-world physical rules.")
    lines.append("- No object is floating or hovering.")
    lines.append("- Objects do not intersect or pass through each other.")
    lines.append("- Object sizes are realistic relative to each other.")
    lines.append("- Objects are placed in stable, physically plausible configurations.")
    lines.append("- Containers fully contain objects placed inside them.")
    lines.append("- No object is unnaturally bent, stretched, or deformed.")
    lines.append("\n")
    
    lines.append("REAL-WORLD CONSISTENCY CONSTRAINTS (HARD):")
    lines.append("- The scene represents a single coherent real-world environment.")
    lines.append("- All objects are commonly found together in this environment.")
    lines.append("- Objects serve a plausible functional role.")
    lines.append("- Avoid random or decorative object placement.")
    lines.append("- Object quantities and groupings are realistic.")
    lines.append("- Materials and object types match the environment.")
    lines.append("\n")


    
    # Inventory
    lines.append("Counting Constraints:")
    lines.append(render_inventory(graph.nodes))
    count_text = [count_to_text(each_count) for each_count in graph.count_spec]
    if count_text:
        lines += count_text
        lines.append("\n")

    # Node details
    lines.append("Object Specification:")
    for node in graph.nodes.values():
        lines.append(node_to_text(node))
    lines.append("\n")
    # classify_nodes = dict()
    # i = 0
    # for obj, node in graph.nodes.items():
    #     find = False
    #     for k, v in classify_nodes:
    #         if node == graph.nodes[k]:
    #             classify_nodes[k].append(obj)
    #             find = True
    #             break
    #     if not find:
    #         classify_nodes[obj] = []
    # for head, items in classify_nodes.items():
    #     lines.append(node_to_text(graph.nodes[head], followed = items))
    #     # if items:
        #     for each in items:
        #         graph.nodes[each].description = 
            
    
    # for n in graph.nodes.values():
    #     lines.append(node_to_text(n))

    # Layout
    lines.append("Layout Description:")
    layout_text = [group_to_text(group) for group in graph.groups]
    if layout_text:
        lines += layout_text
        lines.append("\n")
    # Relations
    # node_map = {n.node_id: n for n in graph.nodes.}
    if len(graph.nodes) <= 10 and graph.edges is not None:
        lines.append("\nSpatial Relation:")
        lines.extend(edges_to_text(graph.edges, graph.nodes))
        lines.append("\n")

    
    # Count anchor
    # lines.append("\nCounting Specifications:")
    lines.append("Spatial and Visibility Constraints:")
    lines.append("- All objects are fully visible within the image boundaries.")
    lines.append("- Each object is spatially separated with clear empty space around it.")
    lines.append("- Do not group objects by color.")
    lines.append(f"- Sizes are adjusted so that all {total_node_num} objects fit comfortably in view.")
    lines.append("\n")
    
    lines.append("Model Behaviors Constraints:")
    lines.append("- Do not add objects, even if the scene feels empty.")
    lines.append("- Do not merge objects with identical attributes.")

    return "\n".join(lines)

def graph_to_text_concise_real_scene(graph: GraphSpec) -> str:
    lines = []
    total_node_num = len(graph.nodes)
    lines.append("Generate an image with the following strict constraints.\n\n")
    # Global
    g = graph.global_spec
    lines.append("Scene Descriptions:")
    lines += global_to_text(g)
    lines.append("\n")
    
    lines.append("GLOBAL RULES (HARD):")
    lines.append("- Photorealistic materials, but simplified shading and uniform lighting per object.")
    lines.append("- Minimize shadows, reflections, and color gradients.")
    lines.append("\n")
    
    lines.append("PHYSICAL PLAUSIBILITY CONSTRAINTS (HARD):")
    lines.append("- All objects obey gravity and are fully supported.")
    lines.append("- No object is floating or hovering.")
    lines.append("- Objects do not intersect or pass through each other.")
    lines.append("- Object sizes are realistic relative to each other.")
    lines.append("- Objects are placed in stable, physically plausible configurations.")
    lines.append("- Containers fully contain objects placed inside them.")
    lines.append("- No object is unnaturally bent, stretched, or deformed.")
    lines.append("\n")
    
    lines.append("REAL-WORLD CONSISTENCY CONSTRAINTS (HARD):")
    lines.append("- The scene represents a single coherent real-world environment.")
    lines.append("- All objects are commonly found together in this environment.")
    lines.append("- Objects serve a plausible functional role.")
    lines.append("- Avoid random or decorative object placement.")
    lines.append("- Object quantities and groupings are realistic.")
    lines.append("- Materials and object types match the environment.")
    lines.append("\n")
    
   
    
    lines.append("Counting Constraints (HARD):")
    lines.append(f"- Exactly {total_node_num} visible objects.")
    lines.append("- No extra, missing, partial, occluded, or merged objects.")
    lines.append("\n")

    # Inventory
    # lines.append("\nCounting Constraints:")
    # lines.append(render_inventory(graph.nodes))
    # lines.append("\n")
    # Node details
    lines.append("Object Requirements:")
    lines += node_to_text_concise(graph.count_spec)
    lines.append("\n")
   

    # Layout
    # lines.append("\nLayout Description:")
    # layout_text = [group_to_text(group) for group in graph.groups]
    # if layout_text:
    #     lines += layout_text
    # lines.append("\n")
   
    # Relations
    # node_map = {n.node_id: n for n in graph.nodes.}
    # if len(graph.nodes) <= 10:
    #     lines.append("\nSpatial Relation:")
    #     lines.extend(edges_to_text(graph.edges, graph.nodes))
    #     lines.append("\n")
    
    # Count anchor
    # count_text = [count_to_text(each_count) for each_count in graph.count_spec]
    # if count_text:
    #     lines.append("\nCounting Specifications:")
    #     lines += count_text
    #     lines.append("\n")
    
    lines.append("Spatial and Visibility Constraints:")
    lines.append("- All objects are fully visible within the image boundaries.")
    lines.append("- Each object is spatially separated with clear empty space around it.")
    lines.append("- Do not group objects by color.")
    lines.append(f"- Sizes are adjusted so that all {total_node_num} objects fit comfortably in view.")
    lines.append("\n")
    
    lines.append("Model Behaviors Constraints:")
    lines.append("- Do not add objects, even if the scene feels empty.")
    lines.append("- Do not merge objects with identical attributes.")
    
    return "\n".join(lines)

def graph_to_text_geomul_concise(graph: GraphSpec, nr: int=0, nc: int=0) -> str:
    total_node_num = nr * nc
    
    node_category = graph.nodes['obj_1'].category
    node_color = graph.nodes['obj_1'].color
    shape_spec = shape_spec_to_text(node_category, node_color)
    shape_spec = '\n'.join(shape_spec)
    plural = SHAPE_SPEC[node_category]['name']
    prompt = f"""
    Front-facing view with a slight downward tilt (front-top oblique view).
    Camera is in front of the grid, looking slightly down (~20–35 degrees).
    NOT top-down, NOT overhead. Mild perspective is allowed.
    Mild perspective distortion is allowed, but the grid must remain clearly {nr} rows × {nc} columns.

    A clean studio scene on a uniform light-gray background.

    Exactly {total_node_num} identical {node_color} {node_category}.
    Lighting: soft studio lighting, gentle shadows allowed.

    Shape Specification:
    {shape_spec}
    - All {plural} have the same small size, shape, orientation, and {node_color} color.

    Layout HARD:
    - Perfect rectangular grid: {nr} rows and {nc} columns.
    - Exactly {nr} rows; each row contains exactly {nc} {plural} (total exactly {total_node_num}).
    - Rows and columns are aligned with the image axes.
    - Rows and columns are straight and evenly spaced.
    - All {plural} fully visible with consistent margins.

    No extra objects, no text.
    """
    return prompt
    