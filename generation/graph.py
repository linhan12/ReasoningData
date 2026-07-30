from dataclasses import dataclass, field, asdict
from typing import Optional, List, Literal, Union, Dict, Any
import json
import yaml
from datetime import datetime
########################################################


    
@dataclass
class Scene:
    type: Optional[Literal["real", "geometric", "graph_diagram"]] = None
    subtype: Optional[
        Literal[
            "indoor", "outdoor", "desk", "supermarket", "street", "industrial",
            "simple_shapes", "mixed_shapes", 
            # "structured_layout", "random layout"
        ]
    ] = None
    
@dataclass
class View:
    distance: Optional[Literal["far", "medium", "close"]] = None
    angle: Optional[Literal["front", "side", "top", "bird-eye"]] = None
########################################################

@dataclass
class Rotation:
    angle: Literal[0, 30, 45, 60, 90, 180] = 0
    axis: Literal["x", "y", "z"] = "z"

    def is_applied(self) -> bool:
        return self.angle != 0
    def __eq__(self, other) -> bool:
        if not isinstance(other, Rotation):
            return False
        return (self.angle == other.angle) and (self.axis == other.axis)



@dataclass
class Flip:
    type: Literal["none", "horizontal", "vertical"] = "none"
    # 注意有些物体不需要，因为是对称的
    def is_applied(self) -> bool:
        return self.type != "none"
    
    def __eq__(self, other) -> bool:
        if not isinstance(other, Flip):
            return False
        return self.type == other.type




@dataclass
class Scale:
    size: Literal["small", "medium", "large"] = "medium"
    ratio: Optional[float] = None

    def is_applied(self) -> bool:
        return self.size != "medium" or self.ratio is not None

    def __eq__(self, other) -> bool:
        if not isinstance(other, Scale):
            return False
        return (self.size == other.size) and (self.ratio == other.ratio)



@dataclass
class Deformation:
    # 是否发生了非刚性形变，以及形变的类型与强度。
    type: Literal["none", "bent", "folded", "twisted", "rolled"] = "none" # 无形变，弯曲，折叠，扭转，螺旋
    degree: Optional[Literal["slight", "moderate", "severe"]] = None

    def is_applied(self) -> bool:
        return self.type != "none"
    def check_feasible_type(self, category):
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
        
    def __eq__(self, other) -> bool:
        if not isinstance(other, Deformation):
            return False
        return (self.type == other.type) and (self.degree == other.degree)


@dataclass
class Layout:
    # 多个物体在空间中的整体排列方式（spatial arrangement）及其紧密程度
    # 同一类 / 同一组物体之间的空间组织模式, 是一种 集合级（set-level / group-level）属性
    type: Literal["grid", "row", "column", "circular", "random"] = "random"
    density: Literal["sparse", "medium", "dense"] = "medium"


@dataclass
class Occlusion:
    degree: Literal["none", "partial", "heavy"]
    # source: Optional[
    #     Literal["object-object", "object-environment"]
    # ] = None
    # transparency: Optional[
    #     Literal["low transparency", "medium transparency", "high transparency"]
    # ] = None
    def is_applied(self) -> bool:
        return self.degree!="none"
    
    def __eq__(self, other) -> bool:
        if not isinstance(other, Occlusion):
            return False
        return self.degree == other.degree


    # is {degree} occluded
    # [by {source}]
    # [through {transparency} objects]
    
@dataclass
class Granularity:
    level: Literal["coarse", "mid", "fine"]
    criteria: Optional[
        List[Literal[
            "category", "color", "size", "orientation",
            "pattern", "texture", "part"
        ]]
    ] = None
    
@dataclass
class Transformation:
    # rotation: 物体围绕某一坐标轴发生的刚性旋转
    # flip: 物体在某一主轴方向上的镜像翻转（reflection),镜像反射
    # scale: 保持形状不变的情况下，整体尺寸发生变化
    # deformation: 非刚性形变，几何结构改变，只使用于非刚性物体，比如软管，绳索，衣物等
    rotation: Rotation = field(default_factory=Rotation)
    
    flip: Flip = field(default_factory=Flip)
    scale: Scale = field(default_factory=Scale)
    deformation: Optional[Deformation] = None
    # layout: Optional[Layout] = None

    def active(self) -> List[str]:
        active = []
        if self.rotation.is_applied():
            active.append("rotation")
        if self.flip.is_applied():
            active.append("flip")
        if self.scale.is_applied():
            active.append("scale")
        if self.deformation and self.deformation.is_applied():
            active.append("deformation")
        if self.layout:
            active.append("layout")
        return active
    def __eq__(self,other) -> bool:
        if not isinstance(other, Transformation):
            return False
        return (self.rotation == other.rotation) and (self.flip == other.flip) and \
            (self.scale == other.scale) and (self.deformation == other.deformation)



########################################################

@dataclass
class GlobalSpec:
    scene: Optional[Scene] = None
    view: Optional[View] = None

@dataclass
class NodeSpec:
    node_id: str
    category: str                # apple, cube, car
    rigid: Optional[bool] = True
    color: Optional[str] = None
    
    # count: Optional[int] = 1
    
    transformation: Optional[Transformation] = None
    # granularity: Optional[Granularity] = None
    occlusion: Optional[Occlusion] = None

    others: Optional[Union[str, List[str]]] = None

    # description: Optional[str] = None
    
    def __eq__(self, other):
        if not isinstance(other, NodeSpec):
            return False
        return (self.category == other.category) and (self.color == other.color) and \
            (self.transformation == other.transformation) and (self.occlusion == other.occlusion)


########################################################

@dataclass
class EdgeSpec:
    source: str          # node_id
    target: str          # node_id or "ENV"
    relation: Literal["occludes", "left-of", "right-of", "in-front-of", "behind", "aligned", "connect", "directly connect"]        # occludes / adjacent / overlapping / aligned
    attributes: Optional[dict] = None
    color: Optional[str] = None

@dataclass
class OcclusionEdge(EdgeSpec):
    relation: Literal["occludes"] = "occludes"
    attributes: Optional[dict] = None


@dataclass
class SpatialEdge(EdgeSpec):
    relation: Literal[
        "left_of", "right_of",
        "in_front_of", "behind",
        "overlapping", "inside"
    ]
    
from typing import ClassVar, List

@dataclass
class GroupSpec:
    _counter:ClassVar[int] = 0
    layout: Layout
    group_id: Optional[str] = None
    member_ids: Optional[list[str]] = None
    # member_ids: List[str]
    # group_id: str = field(init=False)

    def __post_init__(self):
        type(self)._counter += 1
        self.group_id = f"group_{type(self)._counter}"

    
@dataclass
class CountSpec:
    target_filter: Dict[str, str]   # e.g. {"color": "red", "category": "cube"}
    count: int

    def __hash__(self):
        filter_tuple = tuple(sorted(self.target_filter.items()))
        return hash(filter_tuple)

    def __eq__(self, other):
        if not isinstance(other, CountSpec):
            return False
        return self.target_filter == other.target_filter

def merge_count_specs(count_specs:List[CountSpec]) -> List[CountSpec]:
    merged_dict = {}
    for spec in count_specs:
        # filter_key = tuple(sorted(spec.target_filter.items()))
        filter_key = ("category", spec.target_filter["category"], "color", spec.target_filter["color"])
        if filter_key in merged_dict:
            existing = merged_dict[filter_key]
            existing.count += spec.count
        else:
            merged_dict[filter_key] = CountSpec(
                target_filter = spec.target_filter.copy(),
                count = spec.count,
            )
    for key, value in merged_dict.items():
        if key[3] is None or key[3] == "none":
            cate = key[1]
            merged_dict[key].count = sum([spec.count for spec in count_specs if spec.target_filter["category"] == cate])
            
    return list(merged_dict.values())
            

@dataclass
class GraphSpec:
    global_spec: GlobalSpec
    nodes: dict[str, NodeSpec]
    edges: list[EdgeSpec]
    groups: Optional[list[GroupSpec]] = None
    count_spec: Optional[list[CountSpec]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典，处理特殊类型"""
        def serialize_value(value):
            if isinstance(value, datetime):
                return value.isoformat()
            elif hasattr(value, '__dict__'):
                return asdict(value)
            elif isinstance(value, dict):
                return {k: serialize_value(v) for k, v in value.items()}
            elif isinstance(value, list):
                return [serialize_item for serialize_item in value]
            else:
                return value
        
        result = {}
        for field_name, field_value in asdict(self).items():
            result[field_name] = serialize_value(field_value)
        
        result['__version__'] = '1.0'
        result['__type__'] = 'GraphSpec'
        
        return result
        
    def save_json(self, filepath: str, indent: int = 4):
        """保存为JSON文件"""
        data = self.to_dict()
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=indent)
    
    def save_yaml(self, filepath: str):
        """保存为YAML文件"""
        data = self.to_dict()
        
        with open(filepath, 'w', encoding='utf-8') as f:
            yaml.dump(data, f, allow_unicode=True, default_flow_style=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'GraphSpec':
        """从字典创建GraphSpec实例"""
        def deserialize_value(value, target_type=None):
            if isinstance(value, dict):
                # 检查是否是datetime
                if 'isoformat' in str(value):  # 简化检查
                    try:
                        return datetime.fromisoformat(value)
                    except:
                        pass
                
                # 根据target_type重建对象
                if target_type == GlobalSpec:
                    return GlobalSpec(**value)
                elif target_type == NodeSpec:
                    return NodeSpec(**value)
                elif target_type == EdgeSpec:
                    return EdgeSpec(**value)
                elif target_type == GroupSpec:
                    return GroupSpec(**value)
                elif target_type == CountSpec:
                    return CountSpec(**value)
                
                # 普通字典
                return {k: deserialize_value(v) for k, v in value.items()}
            
            elif isinstance(value, list):
                return [deserialize_value(item) for item in value]
            
            else:
                return value
        
        # 移除元数据
        data = {k: v for k, v in data.items() if not k.startswith('__')}
        
        # 重建对象
        global_spec = GlobalSpec(**data['global_spec'])
        
        nodes = {
            node_id: NodeSpec(**node_data)
            for node_id, node_data in data['nodes'].items()
        }
        
        edges = [EdgeSpec(**edge_data) for edge_data in data['edges']]
        
        groups = None
        if data.get('groups'):
            groups = [GroupSpec(**group_data) for group_data in data['groups']]
        
        count_spec = None
        if data.get('count_spec'):
            count_spec = [CountSpec(**count_data) for count_data in data['count_spec']]
        
        return cls(
            global_spec=global_spec,
            nodes=nodes,
            edges=edges,
            groups=groups,
            count_spec=count_spec
        )
    @classmethod
    def load_json(cls, filepath: str) -> 'GraphSpec':
        """从JSON文件加载"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls.from_dict(data)
    
    @classmethod
    def load_yaml(cls, filepath: str) -> 'GraphSpec':
        """从YAML文件加载"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        return cls.from_dict(data)

   


@dataclass
class TaskSpec:
    task_type: Literal["count", "text_recog", "graph_diagram"]
    granularity: Optional[Granularity] = None