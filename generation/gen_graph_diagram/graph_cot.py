import json
import os
import networkx as nx
import random
# "What is the degree of node {NODE}?" A3=A4
def A4_CoT(graph, node):
    if graph.is_directed():
        predecessors = list(graph.predecessors(node))
        successors = list(graph.successors(node))
        in_count = len(predecessors)
        out_count = len(successors)
        assert in_count == graph.in_degree(node), f"unmatched in_degree:{in_count} !={graph.in_degree(node)}"
        assert out_count == graph.out_degree(node), f"unmatched in_degree:{out_count} !={graph.out_degree(node)}"
        total_count = in_count + out_count
        in_nbr = ""
        for predecessor in predecessors:
            in_nbr += f"\n - Arrow from {predecessor} points to {node}."
        out_nbr = ""
        for successor in successors:
            out_nbr += f"\n - Arrow from {node} points to {successor}."

        A4_format = """
        <think>
        1. The question asks for the degree of node {NODE} in a graph. In a directed graph, the total degree is the sum of its in-degree (incoming edges) and out-degree (outgoing edges).
        2. Calculate In-degree. I will look for all arrows pointing towards node {NODE}:
            {IN_NBR}
        3. Calculate Out-degree. I will look for all arrows starting from node {NODE} and pointing away:
            {OUT_NBR}
        4. Total Degree. The total degree is {IN_COUNT} (In-degree) + {OUT_COUNT} (Out-degree) = {TOTAL_COUNT}.
        5. Therefore, the degree of node {NODE} is {TOTAL_COUNT}.
        </think>
        
        So the answer is {TOTAL_COUNT}
        """.format(NODE=node, IN_NBR=in_nbr, OUT_NBR=out_nbr, IN_COUNT=in_count, OUT_COUNT=out_count, TOTAL_COUNT=total_count)
        answer = total_count
    else:
        neighbors = list(graph.neighbors(node))
        nbr_connection = ""
        for nbr in neighbors:
            nbr_connection += f"\n - There is a line connecting {node} to node {nbr}."
        A4_format = """
        <think> 
        1. Based on the provided image of the graph, I first need to locate the target node {NODE}. 
        2. Once node {NODE} is located, I will trace every visible line (edge) that is directly connected to it. 
        3. Tracing the connections from node {NODE}:
        {nbr_connection}
        4. Looking closely at node {NODE}, there are no other lines connected to it. 
        5. Counting these direct connections, I found exactly {COUNT} edges. 
        6. In an undirected graph, the degree of a node is the number of edges connected to it. Therefore, the degree is {COUNT}.</think>

        So the answer is {COUNT}
        """.format(NODE=node, nbr_connection=nbr_connection, COUNT=len(neighbors))
        answer = len(neighbors)
    return A4_format, answer

# what is the total degree in the graph?
def A5_CoT(graph):
    if not graph.is_directed():
        edges = list(graph.edges())
        edges_string = []
        for u,v in edges:
            edges_string.append(f"- Line connecting {u} and {v}.")
        edges_string = "\n".join(edges_string)
        edge_count = len(edges)
        total_degree = 2*edge_count
        A5_format = """
        <think>
        1. The question asks for the total degree of the undirected graph shown in the image.
        2. According to graph theory (the Handshaking Lemma), the sum of degrees of all nodes in an undirected graph is always exactly twice the total number of edges. (Total Degree = 2 × Number of Edges).
        3. Therefore, my visual task is to count the total number of distinct lines (edges) in the image.
        4. Scanning the graph, I can identify the following unique edges connecting the nodes:
            {EDGES_STRING}
        5. Counting them carefully, there are exactly {EDGE_COUNT} visible edges in the graph.
        6. Applying the formula: Total Degree = 2 × {EDGE_COUNT} = {TOTAL_DEGREE}.
        </think>
        
        So the ansewer is {TOTAL_DEGREE}
        """.format(EDGES_STRING=edges_string, EDGE_COUNT=edge_count, TOTAL_DEGREE=total_degree)
        
        answer =  total_degree
    else:
        edges = list(graph.edges())
        edges_string = []
        for i, (u,v) in enumerate(edges):
            edges_string.append(f"- Edge{i}: {u} -> {v}.")
        edges_string = "\n".join(edges_string)
        edge_count = len(edges)
        total_degree = 2*edge_count
        
        A5_format = """
        <think>
        1. The question asks for the total degree of the directed graph. In a directed graph, the total degree is defined as the sum of all in-degrees and all out-degrees of all nodes.
        2. A fundamental property of directed graphs is that every directed edge contributes exactly 1 to the out-degree of its source node and 1 to the in-degree of its target node. Thus, Total Degree = 2 × Total Number of Directed Edges.
        3. I will now visually count every directed edge (arrow) in the image:
            {EDGES_STRING}
        4. The total number of directed edges (arrows) is {EDGE_COUNT}.
        5. Applying the formula: Total Degree = 2 × {EDGE_COUNT} = {TOTAL_DEGREE}.
        </think>
        
        So the answer is {TOTAL_DEGREE}
        """.format(EDGES_STRING=edges_string, EDGE_COUNT=edge_count, TOTAL_DEGREE=total_degree)
        answer =  total_degree
    return A5_format, answer

#  highest degree
def A6_CoT(graph):
    if not graph.is_directed():
        degrees = graph.degree()
        degree_list = list(degrees)
        node_degree_str = []
        nodes = []
        list_of_degrees = []
        for n,d in degree_list:
            if d > 1:
                node_degree_str.append(f"- Node {n} has {d} connected lines. (Degree = {d})")
            elif d == 1:
                node_degree_str.append(f"- Node {n} has {d} connected line. (Degree = {d})")
            list_of_degrees.append(d)
            nodes.append(n)
        node_degree_str = "\n".join(node_degree_str)
        max_degree = max(list_of_degrees)
        A6_format = """
        <think>
        1. To find the highest degree in the provided undirected graph, I need to determine the degree (number of connected edges) for every visible node and then find the maximum value among them.
        2. First, I will scan the image to identify all the nodes present: {LIST_OF_ALL_NODES}.
        3. Now, I will visually inspect each node one by one and count the lines directly connected to it:
           {NODE_DEGREE_STR}
        4. The recorded degrees are: {LIST_OF_DEGREES}.
        5. Comparing these values, the highest number is {MAX_DEGREE}.
        6. Therefore, the highest degree in the graph is {MAX_DEGREE}.
        </think>
        
        The answer is {MAX_DEGREE}
        """.format(NODE_DEGREE_STR=node_degree_str, LIST_OF_DEGREES=list_of_degrees, LIST_OF_ALL_NODES=nodes, MAX_DEGREE=max_degree)
        
    else:
        indegree = dict(graph.in_degree())
        outdegree = dict(graph.out_degree())
        degree_str = []
        degree_list = []
        nodes = []
        for k in indegree.keys():
            ind = indegree[k]
            oud = outdegree[k]
            degree_str.append(f"- Node {k}: has {ind} incoming arrows and {oud} outgoing arrows. Total Degree = {ind} + {oud} = {ind+oud}.")
            degree_list.append(ind+oud)
            nodes.append(k)
        degree_str = "\n".join(degree_str)
        max_degree = max(degree_list)
        
        A6_format = """
        <think>
        1. The question asks for the highest degree in a directed graph. The degree of a node in a directed graph is the sum of its in-degree (incoming arrows) and out-degree (outgoing arrows).
        2. First, I will identify all visible nodes in the graph: {LIST_OF_ALL_NODES}.
        3. Now, I will systematically calculate the total degree for each node:
            {DEGREE_STR}
        4. The recorded total degrees for all nodes are: {LIST_OF_DEGREES}.
        5. Comparing these values, the highest number is {MAX_DEGREE}.
        6. Therefore, the highest degree in the directed graph is {MAX_DEGREE}.
        </think>
        
        <answer>The answer is {MAX_DEGREE}</answer>
        """.format(LIST_OF_ALL_NODES=nodes, DEGREE_STR=degree_str, LIST_OF_DEGREES=degree_list, MAX_DEGREE=max_degree)
    return A6_format, max_degree

def A7_CoT(graph):
    if not graph.is_directed():
        degrees = graph.degree()
        degree_list = list(degrees)
        node_degree_str = []
        list_of_degrees = []
        nodes =[]
        for n,d in degree_list:
            if d > 1:
                node_degree_str.append(f"- Node {n} has {d} connected lines. (Degree = {d})")
            elif d == 1:
                node_degree_str.append(f"- Node {n} has {d} connected line. (Degree = {d})")
            list_of_degrees.append(d)
            
            nodes.append(n)
        node_degree_str = "\n".join(node_degree_str)
        
        max_degree = max(list_of_degrees)
        max_node, _ = max(degree_list, key=lambda x: x[1])
        A7_format = """
        <think>
        1. To find the highest degree in the provided undirected graph, I need to determine the degree (number of connected edges) for every visible node and then find the maximum value among them.
        2. First, I will scan the image to identify all the nodes present: {LIST_OF_ALL_NODES}.
        3. Now, I will visually inspect each node one by one and count the lines directly connected to it:
            {DEGREE_STR}
        4. The recorded degrees are: {LIST_OF_DEGREES}.
        5. Comparing these values, the highest number is {MAX_DEGREE}, which belongs to node(s) {NODE_WITH_MAX}.
        6. Therefore, the node with the highest degree in the graph is {NODE_WITH_MAX}.
        </think>
        
        The answer is {NODE_WITH_MAX}
        """.format(DEGREE_STR=node_degree_str, LIST_OF_DEGREES=list_of_degrees, LIST_OF_ALL_NODES=nodes, MAX_DEGREE=max_degree, NODE_WITH_MAX=max_node)
    
    else:
        indegree = dict(graph.in_degree())
        outdegree = dict(graph.out_degree())
        degree_str = []
        degree_list = []
        nodes = []
        node_degrees = []
        for k in indegree.keys():
            ind = indegree[k]
            oud = outdegree[k]
            degree_str.append(f"- Node {k}: has {ind} incoming arrows and {oud} outgoing arrows. Total Degree = {ind} + {oud} = {ind+oud}.")
            degree_list.append(ind+oud)
            node_degrees.append([k, ind+oud])
            nodes.append(k)
        degree_str = "\n".join(degree_str)
        max_degree = max(degree_list)
        max_node, _ = max(node_degrees, key=lambda x: x[1])
        A7_format = """
        <think>
        1. The question asks for the highest degree in a directed graph. The degree of a node in a directed graph is the sum of its in-degree (incoming arrows) and out-degree (outgoing arrows).
        2. First, I will identify all visible nodes in the graph: {LIST_OF_ALL_NODES}.
        3. Now, I will systematically calculate the total degree for each node:
            {DEGREE_STR}
        4. The recorded total degrees for all nodes are: {LIST_OF_DEGREES}.
        5. Comparing these values, the highest number is {MAX_DEGREE}, which belongs to node(s) {NODE_WITH_MAX}.
        6. Therefore, the node with the highest degree in the directed graph is {NODE_WITH_MAX}.
        </think>
        
        The answer is {NODE_WITH_MAX}
        """.format(DEGREE_STR=degree_str, LIST_OF_ALL_NODES=nodes, LIST_OF_DEGREES=degree_list, MAX_DEGREE=max_degree, MAX_NODE=max_node)
    return A7_format, max_node

# in-degree
def A8_CoT(graph, node):
    in_neighbors = list(graph.predecessors(node))
    out_neighbors = list(graph.successors(node))
    if len(in_neighbors) > len(out_neighbors):
        for _ in range(len(in_neighbors) - len(out_neighbors)):
            out_neighbors.append(None)
    elif len(in_neighbors) < len(out_neighbors):
        for _ in range(len(out_neighbors) - len(in_neighbors)):
            in_neighbors.append(None)
    nbr_str = []
    count = 0
    for pre, suc in zip(in_neighbors, out_neighbors):
        
        if pre is not None:
            count += 1
            nbr_str.append(f"- Line connected to {pre}: The arrowhead points towards {node}. This is an incoming edge. (Count = {count})")
            
        if suc is not None:
            nbr_str.append(f"- Line connected to {suc}: The arrowhead points away from {node} (towards {suc}). I will ignore this as it is an out-degree.")
    nbrs_str = "\n".join(nbr_str)
    A8_format = """
    <think>
    1. The in-degree is defined strictly as the number of directed edges (arrows) pointing towards node {NODE}.
    2. First, I will locate node {NODE} in the image.
    3. Next, I will inspect every line connected to node {NODE} and check the direction of its arrowhead:
        {NBR_STR}
    4. Having checked all connections around node {NODE}, I found exactly {COUNT} arrowheads pointing directly at it.
    5. Therefore, the in-degree of node {NODE} is {COUNT}.
    </think>
    The answer is {COUNT}
    """.format(NBR_STR=nbrs_str, NODE=node, COUNT=count)
    return A8_format, count

def A9_CoT(graph, node):
    in_neighbors = list(graph.predecessors(node))
    out_neighbors = list(graph.successors(node))
    if len(in_neighbors) > len(out_neighbors):
        for _ in range(len(in_neighbors) - len(out_neighbors)):
            out_neighbors.append(None)
    elif len(in_neighbors) < len(out_neighbors):
        for _ in range(len(out_neighbors) - len(in_neighbors)):
            in_neighbors.append(None)
    nbr_str = []
    count = 0
    for pre, suc in zip(in_neighbors, out_neighbors):
        if suc is not None:
            count += 1
            nbr_str.append(f"- Line connected to {suc}: The starts at {node} and points towards {suc}. This is an outgoing edge. (Count = {count})")
            
        if pre is not None:
            nbr_str.append(f"- Line connected to {pre}: The arrowhead points directly at {node}. This is an incoming edge, so I will ignore it.")
    nbrs_str = "\n".join(nbr_str)
    A9_format = """
    <think>
    1. The out-degree is strictly defined as the number of directed edges (arrows) that originate from node {NODE} and point away from it.
    2. First, I will locate node {NODE} in the image.
    3. Next, I will visually inspect every line connected to {NODE} to determine its starting point and direction:
        {NBR_STR}
    4. After checking all connections around node {NODE}, I found exactly {COUNT} arrows originating from it.
    5. Therefore, the out-degree of node {NODE} is {COUNT}.
    </think>
    
    The answer is {COUNT}
    """.format(NBR_STR=nbr_str, COUNT=count, NODE=node)
    return A9_format, count


# "Is there an edge between node {NODE_1} and node {NODE_2}?"
def A10_CoT(graph, node_1, node_2):
    # yes
    if graph.has_edge(node_1, node_2):
        A10_format = """
        <think>
        1. Step 1: Locate nodes. First, I will locate node {NODE_1} in the image. Next, I will locate node {NODE_2}.
        2. Step 2: Visual tracing. I will look at the space and paths directly between these two nodes to see if there is a continuous line linking them.
        3. Tracing carefully from {NODE_1}, I can follow a visible line that goes directly to {NODE_2}
        4. Since a direct, continuous connection exists, the answer is Yes.
        </think>
        
        The answer is yes
        """.format(NODE_1=node_1, NODE_2=node_2)
        answer = "Yes"
    else:
        # no
        answer = "No"
        A10_format = """
        <think>
        1. Step 1: Locate nodes. First, I will locate node {NODE_1} in the image. Next, I will locate node {NODE_2}.
        2. Step 2: Visual tracing. I will look at the space and paths directly between these two nodes to see if there is a continuous line linking them.
        3. Looking at the direct space between {NODE_1} and {NODE_2}, there is no unbroken line connecting them directly.
        4. Therefore, they are not directly connected. The answer is No.
        </think>
        
        The answer is no
        """.format(NODE_1=node_1, NODE_2=node_2)

    return A10_format, answer

    # "Are node {NODE_1} and node{NODE_2} neighbors?"
def A11_CoT(graph, node_1, node_2):
    # yes
    if node_2 in graph.neighbors(node_1):
        answer="Yes"
        A11_format = """
        <think>
        1. Definition Check: In an undirected graph, two nodes are considered neighbors if and only if there is a direct, continuous edge (line) connecting them. Physical closeness in the drawing does not make them neighbors without a line.
        2. Locate Nodes: First, I will locate node {NODE_1} and node {NODE_2} in the image.
        3. Visual Tracing: Now, I will look closely at the space between them. Starting from {NODE_1}, I will trace the paths radiating from it to see if any line leads straight to {NODE_2}.
        4. Tracing the line from {NODE_1}, I can see it directly connects to {NODE_2} without passing through any other nodes.
        5. Since they share a direct edge, they meet the definition of neighbors.
        </think>
        
        The answer is yes
        """.format(NODE_1=node_1, NODE_2=node_2)
    else:
        answer="No"
    # no
        A11_format = """
        <think>
        1. Definition Check: In an undirected graph, two nodes are considered neighbors if and only if there is a direct, continuous edge (line) connecting them. Physical closeness in the drawing does not make them neighbors without a line.
        2. Locate Nodes: First, I will locate node {NODE_1} and node {NODE_2} in the image.
        3. Visual Tracing: Now, I will look closely at the space between them. Starting from {NODE_1}, I will trace the paths radiating from it to see if any line leads straight to {NODE_2}.
        4. Looking strictly at the space directly between {NODE_1} and {NODE_2}, there is no continuous line linking them.
        5. The absence of a direct connecting line means they are not neighbors.
        </think>
        
        The answer is no
        """.format(NODE_1=node_1, NODE_2=node_2)
    
    return A11_format, answer

def A11_2_CoT(graph, node):
    #  what are the neighbors of node {node}
    edges = []
    nbrs = []
    for nbr in list(graph.neighbors(node)):
        edges.append(f"- Edge ({node}, {nbr})")
        nbrs.append(nbr)
    edges = "\n".join(edges)
    sort_nbrs = sorted(nbrs)
    
    A11_2_format = """
    <think>
    1. To find the neighbors of node {NODE_1}, I will first identify all edges in the image that involve node {NODE_1}.
    2. Looking at the graph, I can visually extract the following undirected edges connected to {NODE_1}:
        {EDGES}
    3. I will list these unique nodes in alphabetical/numerical order to ensure completeness.
    4. The identified neighbors are [{SORTED_LIST}].
    </think>
    
    Answer: {SORTED_LIST}
    """.format(NODE_1=node, EDGES=edges, SORTED_LIST=sort_nbrs)
    return A11_2_format, sort_nbrs

# in the same connected component
def A12_CoT(graph, node_1, node_2):
    connected = nx.has_path(graph, source=node_1, target=node_2)
    
    if connected:
    # yes
        all_path = nx.all_simple_paths(graph,source=node_1, target=node_2)
        random_path = random.choice(all_path)
        start = node_1
        path_str = []
        for p in random_path[1:-1]:
            path_str.append(f"- From {start}, I can move along an edge to node {p}.")
            start = p
        path_str.append(f"- From {start}, there is a direct edge to {node_2}.")
        path_str = "\n".join(path_str)
        trace = node_1
        for n in random_path[1:]:
            tract += f" -> {n}"
        A12_format = """
        <think>
        1. The question asks whether node {NODE_1} and node {NODE_2} belong to the same connected component. This means I need to verify if there is any continuous path of edges connecting them.
        2. Locate Target Nodes: First, I locate {NODE_1} and {NODE_2} in the image.
        3. Visual Path Tracing: I will attempt to trace a path starting from {NODE_1} to see if I can reach {NODE_2}.
        4.  Tracing the lines carefully:
            {PATH}
        5. Path Confirmation: I have successfully traced a valid continuous path: {TRACE}.
        6. Because a valid path exists between them, they are in the same connected component.
        </think>
        
        The answer is yes
        """.format(PATH=path_str, NODE_1=node_1, NODE_2=node_2, TRACE=trace)
        answer = "Yes"
    else:
        answer = "No"
        # no
        cluster_1_nodes = nx.node_connected_component(graph, node_1)
        cluster_2_nodes = nx.node_connected_component(graph, node_2)
        A12_format = """
        <think>
        1. The question asks whether node {NODE_1} and node {NODE_2} belong to the same connected component.  I need to check if any path connects them.
        2. Locate Target Nodes: First, I locate {NODE_1} and {NODE_2} in the image.
        3. Cluster Isolation Analysis: Instead of just looking for a path, I will examine the entire cluster (subgraph) attached to {NODE_1}.
            - Tracing all possible connections from {NODE_1}, the nodes reachable are: {CLUSTER_1_NODES}.
            - Looking closely at the boundaries of this cluster, there are no outgoing edges connecting to any other parts of the graph.
        4. Check Target: Now, I look at {NODE_2}. It is part of a completely separate cluster comprising nodes {CLUSTER_2_NODES}.
        5. Visual Crossing Check: Even if there are lines from Cluster 1 and Cluster 2 that visually cross each other in the drawing, they do not share a common junction node. There is empty space or a pure crossing without a connection.
        6. Since {NODE_1}'s cluster is entirely physically separated from {NODE_2}'s cluster, no path exists.
        7. Therefore, they are not in the same connected component.
        </think>
        
        The answer is no
        """.format(NODE_1=node_1, NODE_2=node_2, CLUSTER_1_NODES=cluster_1_nodes, CLUSTER_2_NODES=cluster_2_nodes)
    
    return A12_format, answer

# "Are node {NODE_1} and node {NODE_2} in the same weakly connected component?"
def A13_CoT(graph, node_1, node_2):
    connected = any(node_1 in comp and node_2 in comp
                for comp in nx.weakly_connected_components(graph))
    und_graph = graph.to_undirected()
    if connected:
        
        path = nx.all_simple_paths(und_graph, source=node_1, target=node_2)
        random_path = random.choice(path)
        start = node_1
        path_str = []
        for idx, p in enumerate(random_path[1:-1]):
            if idx == 0:
                path_str.append(f"- Starting at {start}, I can move along an edge to node {p}(ignoring the arrow direction).")
            else:
                path_str.append(f"- From {start}, I can move along an edge to node {p}.")
            start = p
        path_str.append(f"- Finally, from {start}, I move along to an edge directly to {node_2}.")
        path_str = "\n".join(path_str)
        trace = node_1
        for n in random_path[1:]:
            tract += f" -> {n}"
        A13_format = """
        <think>
        1. Definition Check: Two nodes are weakly connected if there is a path between them when we completely ignore the direction of the arrows (treating all directed edges as undirected lines).
        2. Locate Target Nodes: I will first locate {NODE_1} and {NODE_2} in the image.
        3. Visual Path Tracing (Ignoring Direction): I will now attempt to trace a continuous line between them, moving along the edges regardless of whether the arrow points forwards or backwards along my path.
        4. Tracing the path:
            {PATH}
        5. conclusion: I have found a continuous physical path linking the two nodes: {TRACE}.
        6. Since a path exists when ignoring edge directions, they are in the same weakly connected component.
        </think>
        
        The answer is yes
        """.format(NODE_1=node_1, NODE_2=node_2, PATH=path_str, TRACE=trace)
        answer = "Yes"
    else:
        answer = "No"
    # no
        cluster_1_nodes = nx.node_connected_component(und_graph, node_1)
        cluster_2_nodes = nx.node_connected_component(und_graph, node_2)
        A13_format = """
        <think>
        1. Definition Check: Two nodes are weakly connected if there is a path between them when we completely ignore the direction of the arrows (treating all directed edges as undirected lines).
        2. Locate Target Nodes: I have located {NODE_1} and {NODE_2} in the graph.
        3. Cluster Analysis (Ignoring Direction): I will look at the entire group of nodes physically attached to {NODE_1} through any lines (incoming or outgoing).
            - Tracing all connected lines starting from {NODE_1}, I can reach the nodes: [{CLUSTER_1_NODES}].
            - Looking closely at the boundaries of this group, there are no lines whatsoever extending outwards to any other part of the image.
        4. Check Target: Now I look at {NODE_2}. It belongs to a completely separate visual cluster consisting of [{CLUSTER_2_NODES}].
        5. Visual Verification: Scanning the space between {NODE_1}'s cluster and {NODE_2}'s cluster, there is an absolute physical separation. No lines (arrows) bridge the two groups.
        6. Because there is no underlying undirected path connecting them, they are in different weakly connected components.
        </think>
        
        The answer is no
        """.format(NODE_1=node_1, NODE_2=node_2, CLUSTER_1_NODES=cluster_1_nodes, CLUSTER_2_NODES=cluster_2_nodes)
    return A13_format,answer

def A14_CoT(graph, node_1, node_2): 
    # are node1 and node2 in the same strong connectd component
    connected = any(node_1 in comp and node_2 in comp
                for comp in nx.strongly_connected_components(graph))
    if connected:
        path = nx.all_simple_paths(graph, source=node_1, target=node_2)
        random_path1 = random.choice(path)
        start = node_1
        path_str1 = []
        for idx, p in enumerate(random_path1[1:]):
            if idx == 0:
                path_str1.append(f"- Starting at {start}, following the outgoing arrow, I can move {p}.")
            else:
                path_str1.append(f"- From {start}, following the arrow, I can reach {p}.")
            start = p
        
        path_str1 = "\n".join(path_str1)
        trace1 = node_1
        for n in random_path1[1:]:
            tract1 += f" -> {n}"
            
        path = nx.all_simple_paths(graph, source=node_2, target=node_1)
        random_path2 = random.choice(path)
        start = node_2
        path_str2 = []
        for idx, p in enumerate(random_path2[1:]):
            if idx == 0:
                path_str2.append(f"- Now starting at {start}, I must find a way back. Following its outgoing arrow, I move to {p}.")
            else:
                path_str2.append(f"- From {start}, following the arrow, I can reach {p}.")
            start = p

        path_str2 = "\n".join(path_str2)
        trace2 = node_2
        for n in random_path2[1:]:
            tract1 += f" -> {n}"
        A14_format = """
        <think>
        1. Definition Check: Two nodes are in the same Strongly Connected Component if and only if there is a valid directed path from {NODE_1} to {NODE_2}, AND a valid directed path from {NODE_2} back to {NODE_1}. I must strictly follow the direction of the arrowheads.
        2. Locate Nodes: I have located {NODE_1} and {NODE_2} in the image.
        3. Step 1: Forward Path ({NODE_1} to {NODE_2}):
            {PATH_STR1}
            - Forward path exists: {TRACE1}
        4. Step 2: Return Path ({NODE_2} to {NODE_1}):
            {PATH_STR2}
            - Return path exists: {TRACE2}.
        5. conclusion: Since I can travel from {NODE_1} to {NODE_2} and back from {NODE_2} to {NODE_1} strictly following the arrows, they are in the same strongly connected component.
        </think>

        The answer is yes
        """.format(NODE_1=node_1, NODE_2=node_2, PATH_STR1=path_str1, PATH_STR2=path_str2, )
        answer = "Yes"
    else:
        if nx.has_path(graph, node_1, node_2):
            path = nx.all_simple_paths(graph, source=node_1, target=node_2)
            random_path = random.choice(path)
            path_str1 = node_1
            start = node_1
            for p in random_path[1:]:
                path_str1 += f" -> {p}"
            successors = list(graph.successors(node_2))
            A14_format = """
            <think>
            1. To determine if {NODE_1} and {NODE_2} are in the same strongly connected component, I need to verify if there is a directed path in both directions between them.
            2. Locate Nodes: I have located {NODE_1} and {NODE_2} in the graph.
            3. Step 1: Checking {NODE_1} to {NODE_2}:
                - Following the arrows from {NODE_1}, I can trace a path: {PATH_STR1}. A forward path exists.
            4. Step 2: Checking {NODE_2} back to {NODE_1}:
                - Now, I start at {NODE_2} and try to return to {NODE_1}.
                - Looking at {NODE_2}, I see its outgoing arrows lead to {SUCCESSOR}.
                - Tracing these paths forward, none of them loop back to {NODE_1}.
                - I cannot find any valid directed path from {NODE_2} back to {NODE_1}.
            5. conclusion: While {NODE_1} can reach {NODE_2}, the reverse is not true. Therefore, they are not in the same strongly connected component.
            </think>
            
            The answer is no
            """.format(NODE_1=node_1, NODE_2=node_2, PATH_STR1=path_str1, SUCCESSOR=successors)
        elif nx.has_path(graph, node_2, node_1):
            # path = nx.all_simple_paths(graph, source=node_2, target=node_1)
            # random_path = random.choice(path)
            # path_str2 = node_2
            # start = node_2
            # for p in random_path[1:]:
            #     path_str1 += f" -> {p}"
            successors = list(graph.successors(node_1))
            A14_format = """
            <think>
            1. To determine if {NODE_1} and {NODE_2} are in the same strongly connected component, I need to verify if there is a directed path in both directions between them.
            2. Locate Nodes: I have located {NODE_1} and {NODE_2} in the graph.
            3. Step 1: Checking {NODE_1} to {NODE_2}:
                - Now, I start at {NODE_1} and try to return to {NODE_2}.
                - Looking at {NODE_1}, I see its outgoing arrows lead to {SUCCESSOR}.
                - Tracing these paths forward, none of them loop back to {NODE_1}.
                - I cannot find any valid directed path from {NODE_1} to {NODE_2}.
            5. conclusion: {NODE_1} cannot reach {NODE_2}. Therefore, they are not in the same strongly connected component.
            </think>
            
            The answer is no
            """.format(NODE_1=node_1, NODE_2=node_2, SUCCESSOR=successors)
        
        answer = "No"
    return A14_format, answer

def A15_CoT(graph, node_1, node_2):
    # Is there a directed edge from node {NODE_1} to node {NODE_2}?
    has_edge= graph.has_edge(node_1, node_2)
    if has_edge:
        A15_format = """
        <think>
        1. The question asks whether node {NODE_1} points directly to node {NODE_2}. This requires a directed edge starting at {NODE_1} and ending at {NODE_2}.
        2. Step 1: Locate Source. I first locate the source node {NODE_1} in the image.
        3. Step 2: Trace Outgoing Edges. I will examine all lines originating from {NODE_1}.
            - I see a line starting from {NODE_1} and moving towards {NODE_2}.
            - Looking closely at the end of this line near {NODE_2}, there is a visible arrowhead pointing at {NODE_2}.
        4. Step 3: Verification. The line starts exactly at {NODE_1} and its arrow tip touches {NODE_2}.
        5. Therefore, node {NODE_1} does point to node {NODE_2}.
        </think>
        
        The answer is yes
        """.format(NODE_1=node_1, NODE_2=node_2)
        answer = "Yes"
    else:
        A15_format = """
        <think>
        1. The question asks if {NODE_1} points to {NODE_2}. I need to find an arrow that originates from {NODE_1} and terminates at {NODE_2}.
        2. Locate Nodes: I have located both {NODE_1} and {NODE_2}.
        3. Inspect the Connection and Direction:
            - I see a directed edge connecting {NODE_1} and {NODE_2}, but the arrowhead is pointing at {NODE_1}.
            - or I cant see a directed edge connecting {NODE_1} and {NODE_2}
        4. Since there is no arrow originating from {NODE_1} that points to {NODE_2}, the answer is No.
        </think>
        
        The answer is no
        """.format(NODE_1=node_1, NODE_2=node_2)
        answer = "No"
    return A15_format, answer

#  Is there a cycle in the graph?
def A16_CoT(graph):
    try:
        # 查找并返回图中的任意一个环
        cycle_edges = nx.find_cycle(graph)
        print(f"发现环: {cycle_edges}")
    except nx.NetworkXNoCycle:
        cycle_edges = False
    if cycle_edges:
        cycles = nx.symple_cycles(graph)
        cycle = list(random.choice(cycles))
        start = cycle[0]
        path = []
        path.append(f"- Start at {start}.")
        for p in cycle[1:]:
            path.append(f"Follow the edge to {p}.")
        path.append(f"- Follow the final edge from {p} back to the starting node, {start}.")
        path = "\n".join(path)
        cycle.append(start)
        A16_format = """
        <think>
        1. A cycle is a continuous path that starts and ends at the exact same node without retracing any edge.
        2. Visual Scanning for Closed Shapes: I will scan the overall image looking for any closed geometric loops formed by the edges and nodes.
        3. Identify Potential Loop: I spot a closed structure involving nodes {CYCLE}.
        4. Path Verification: Let me trace the connections step-by-step to confirm it is a valid cycle:
            {PATH}
        5. conclusion: Because I successfully traced a path that returns to its origin ({START_NODE} -> ... -> {START_NODE}), a valid cycle exists.
        </think>
        
        The answer is yes
        """.format(CYCLE=cycle, PATH=path, START_NODE=start)
        answer = "Yes"
    else:
        # no. need more consideration.
        A16_format = """
        <think>
        1. A cycle is a continuous path that starts and ends at the exact same node without retracing any edge.
        2. Visual Scanning for Closed Shapes: I will scan the overall image looking for any closed geometric loops formed by the edges and nodes.
        3. Scanning each path, I cannot find a closed geometric loops.
        4. conclusion: No valid cycle exists.
        </think>
        
        The answer is no
        """
        answer = "No"
    
    return A16_format, answer

# How many unque cycles include node {NODE_1} in total?
def A16_2_CoT(graph, node_1):
    if not graph.is_directed():
        # has_cycle = len(list(nx.cycle_basis(G))) > 0
        DG = nx.DiGraph()
        DG.add_edges_from(graph.edges())
        DG.add_edges_from([(v,u) for u, v in graph.edges()])
        cycles = list(nx.simple_cycles(DG))
        
    else:
        cycles = list(nx.simple_cycles(graph))
    count = 0
    for cycle in cycles:
        if node_1 in cycle:
            count += 1
    path_str = []
    path_trace_list =[]
    for i, cycle in enumerate(list(cycles)):
        node_2 = cycle[1]
        trace = f"{node_1}-{node_2}"
        path = f"- Path {i+1}: Starting at {node_1}, I trace to {node_2}, "
        for n in cycle[2:]:
            trace += f"-{n}"
            path += f"then to {n}, "
        path += f"and back to {node_1}. This forms Cycle {i+1}: {trace}"
        path_trace_list.append(trace)
        path_str.append(path)    
    path_str = "\n".join(path_str)  
    A16_2_format = """
    <think>
    1. Definition Check: A cycle is a path that starts and ends at the same node without repeating edges or intermediate nodes. Two cycles are the same if they contain the exact same set of nodes and edges, regardless of the starting point or direction of traversal (e.g., {NODE_1}-X-Y-{NODE_1} is the same as {NODE_1}-Y-X-{NODE_1}).
    2. Visual Exploration: I will start tracing from node {NODE_1} along its connected edges to find paths that loop back to it.
        {PATH_STR}
    3. Final Count: I have identified a list of unique, distinct geometric loops that pass through {NODE_1}. There are exactly {COUNT} such unique cycles.
    </think>
    
    The answer is {COUNT}
    """.format(NODE_1=node_1, PATH_STR=path_str, COUNT=count)

    
    return A16_2_format

# what is the length of the smallest cylcle?
def A16_1_1(graph):
    if graph.is_directed():
        cycles = list(nx.simple_cycles(graph))
        if not cycles:
            return "No cycle."
        smallest = min(cycles, key = len)
        min_cycle_len = len(smallest)
        # if version == 1:
        #     # return cycle length
        #     return len(smallest)
        # else:
        #     # return cycle
        #     return smallest
    else:
        from collections import deque, defaultdict
        min_cycle_len = float('inf')
        min_cycle = None
        n = len(list(G.nodes))
        for start_node in G.nodes:
            dist = {node: -1 for node in G.nodes}
            parent = {node: None for node in G.nodes}
            
            dist[start_node] = 0
            queue = deque([start_node])
            while queue:
                u = queue.popleft()
                if dist[u] * 2 >= min_cycle_len:
                    break
                for v in G.neighbors(u):
                    if dist[v] == -1:
                        # 未访问过：记录信息，入队
                        dist[v] = dist[u] + 1
                        parent[v] = u
                        queue.append(v)
                    
                    elif v != parent[u]:
                        # 已访问过，且不是回头路 -> 发现环
                        current_len = dist[u] + dist[v] + 1
                        
                        if current_len < min_cycle_len:
                            min_cycle_len = current_len
                            
                            # --- 路径重构 ---
                            # 此时环的闭合处是边 (u, v)
                            # 我们分别从 u 和 v 回溯到 start_node
                            
                            # 1. 路径 u -> start
                            path_u = []
                            curr = u
                            while curr is not None:
                                path_u.append(curr)
                                curr = parent[curr]
                            
                            # 2. 路径 v -> start
                            path_v = []
                            curr = v
                            while curr is not None:
                                path_v.append(curr)
                                curr = parent[curr]
                            # 3. 拼接: start -> ... -> u -> v -> ... -> start
                            # path_u 是 [u, ..., start]，逆序后变为 [start, ..., u]
                            # path_v 是 [v, ..., start]
                            min_cycle = path_u[::-1] + path_v
    check_str = []
    check_str.append("- Check for Length 1(Self-loops): Since there is no node has an edge lopping directly back to itself, the self-loops (Length-1 cycle) doesn't exist.")
    check_str.append(
    """- Check for Length 2 (Multiple/Bidirectional edges): I scan for any two nodes connected by more than one distinct edge (forming an eye/lens shape).
            - result: I see no such structures."""
    )
    if min_cycle_len > 3:
        check_str.append("""
            - Check for Length 3 (Triangles): I scan the graph for any 3 nodes forming a closed triangular shape.
            - result: I see no triangles.          
    """)
    elif min_cycle_len == 3:
        trace = f"{min_cycle[0]}-{min_cycle[1]}-{min_cycle[2]}-{min_cycle[0]}"
        check_str.append(f"""
            - Check for Length 3 (Triangles): I scan the graph for any 3 nodes forming a closed triangular shape.
            - result: I spot a triangle formed by {trace}.          
    """)
        
    if min_cycle_len > 4:
        check_str.append("""
            - Check for Length 4 (Squares/Quadrilaterals): I scan for closed paths of 4 nodes.
            - result: I see no squares.          
    """)
    elif min_cycle_len == 4:
        trace = f"{min_cycle[0]}-{min_cycle[1]}-{min_cycle[2]}-{min_cycle[3]}-{min_cycle[0]}"
        check_str.append(f"""
            - Check for Length 4 (Squares/Quadrilaterals): I scan for closed paths of 4 nodes.
            - result: I spot a square formed by {trace}.          
    """)
    if min_cycle_len > 5:
        check_str.append("""
            - Check for Length 5: I scan for closed paths of 5 nodes.
            - result: I see no closed paths of 5 nodes.          
    """)
    elif min_cycle_len == 5:
        trace = f"{min_cycle[0]}-{min_cycle[1]}-{min_cycle[2]}-{min_cycle[3]}-{min_cycle[4]}-{min_cycle[0]}"
        check_str.append(f"""
            - Check for Length 5: I scan for closed paths of 5 nodes.
            - result: I spot a square formed by {trace}.          
    """)
    check_str = "\n".join(check_str)
    A16_1_1_format = """
    <think>
    1. The question asks for the length of the smallest cycle in the graph. The length of a cycle is the number of edges (or nodes) it contains.
    2. To find the smallest one, I will search for cycles in increasing order of size: Length 1, Length 2, Length 3, and so on.
        {check_str}
    3. conclusion: The first and smallest closed loop I successfully identified is the {CYCLE_PATH}. Counting its edges, the length is {MIN_LENGTH}.
    </think>
    
    Answer: {MIN_LENGTH}
    """.format(MIN_LENGTH=min_cycle_len, check_str=check_str, CYCLE_PATH=trace)
    return A16_1_1_format
#  is there a path from node1 to node2
def A17_CoT(graph, node_1, node_2):
    path = random.choice(list(nx.all_simple_paths(graph, node_1, node_2)))
    trace = []
    N = len(path)
    trace.append(
        f"step1: From {node_1}, I trace a connecting line to {path[1]}."
    )
    for i in range(1, len(path)-1):
        trace.append(
            f"step{i+1}: From {path[i]}, I continue tracing the next connecting line to node {path[i+1]}."
        )
    trace.append(
        f"step{N}: From {path[-2]}, I trace a direct line that lands exactly on the target node {node_2}"
    )
    trace_str = "\n".join(trace)
    path_str = " - ".join(path)
    # 这个问题的所有answer都是yes所以只需考虑yes的情况
    A17_format = """
    <think>
    1. A path is a continuous sequence of edges connecting the nodes (following arrow directions if it is a directed graph).
    2. Locate Endpoints: First, I locate the starting node {NODE_1} and the target node {NODE_2} in the image.
    3. Step-by-step Tracing: I will start at {NODE_1} and visually trace the connected lines to see if I can navigate to {NODE_2}.
        {TRACE}
    4. validation: I have successfully traced an unbroken, continuous route: {PATH}.
    </think>
    
    Answer: Yes
    """.format(TRACE=trace_str, NODE_1=node_1, NODE_2=node_2, PATH=path_str)
    
    
    return A17_format

# the length of the shortest path from node1 to node2, same for A18_2
def A18_CoT(graph, node_1, node_2):
    A18_format ="""
    <think>
    1. The question asks for the shortest path length (minimum number of edges) from node {NODE_1} to node {NODE_2}.
    2. Locate Endpoints: I have located the start node {NODE_1} and the target node {NODE_2} in the graph.
    3. Explore Potential Paths:
        - Path A: I can trace a path: {NODE_1} -> {INT_A1} -> {INT_A2} -> {NODE_2}. This path has {LEN_A} edges.
        - Path A: I can trace another path: {NODE_1} -> {INT_A1} -> {INT_A2} -> {NODE_2}. This path has {LEN_B} edges.
    4. comparison: Between Path A (length {LEN_A}) and Path B (length {LEN_B}), the minimum value is {LEN_B}.
    5. Therefore, the shortest path length is {LEN_B}.
    
    </think>
    
    Answer:{LEN_B}
    """
    return A18_format

# the shortest path from node1 to ndoe2
def A18_2_CoT(graph, node_1, node_2):
    A18_format ="""
    <think>
    1. The question asks for the shortest path (with minimum number of edges) from node {NODE_1} to node {NODE_2}.
    2. Locate Endpoints: I have located the start node {NODE_1} and the target node {NODE_2} in the graph.
    3. Explore Potential Paths:
        - Path A: I can trace a path: {NODE_1} -> {INT_A1} -> {INT_A2} -> {NODE_2}. This path has {LEN_A} edges.
        - Path A: I can trace another path: {NODE_1} -> {INT_A1} -> {INT_A2} -> {NODE_2}. This path has {LEN_B} edges.
    4. comparison: Between Path A (length {LEN_A}) and Path B (length {LEN_B}), the minimum value is {LEN_B}.
    5. Therefore, the shortest path is {PATH_B}.
    
    </think>
    
    Answer:{PATH_B}
    """
    return A18_format

# "If the edge between {NODE_1} and {NODE_2} is removed, can {NODE_1} still reach {NODE_3}?"
def A19_CoT(graph, node_1, node_2, node_3):
    A19_format = """
    <think>
    1. 
    </think>
    
    Answer: {}
    """
    
def A20_normal_CoT(graph, node):
    format = """
    <think>
    
    
    </think>
    
    Answer: {}
    """
    
    return format
def A20_weak_CoT(graph, node):
    format = """
    <think>
    
    
    </think>
    
    Answer: {}
    """
    return format

def A20_strong_CoT(graph, node):
    format = """
    <think>
    
    
    </think>
    
    Answer: {}
    """
    return format