# backend/routing.py
"""
Robust routing utilities used by backend.app:
- build_graph(df): builds/loads an OSM graph (if osmnx available and graph cached),
  otherwise builds a KNN fallback graph using coordinates from the dataset.
- compute_route_coords(df, G, src_loc, dst_loc): returns polyline coords and debug info.

This file intentionally keeps logic simple and defensive for Windows/conda setups.
"""
import os
import json
import math
import traceback
import networkx as nx

# try to import osmnx; it's optional
try:
    import osmnx as ox
    OSMNX_AVAILABLE = True
except Exception:
    ox = None
    OSMNX_AVAILABLE = False

OSM_CACHE = "backend/models/osm_graph.graphml"
LOC_COORDS = "backend/models/location_coords.json"


# ---------- helpers ----------
def haversine(lat1, lon1, lat2, lon2):
    """Return distance in kilometers between two lat/lon points."""
    R = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def safe_load_json(path):
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def load_location_coords():
    """
    Load location -> {lat, lon, count} mapping created earlier.
    Keys are returned normalized (lower().strip()).
    """
    raw = safe_load_json(LOC_COORDS)
    out = {}
    for k, v in raw.items():
        try:
            out[k.lower().strip()] = {
                "loc": k,
                "lat": float(v.get("lat")) if v.get("lat") is not None else None,
                "lon": float(v.get("lon")) if v.get("lon") is not None else None,
                "count": int(v.get("count", 0))
            }
        except Exception:
            out[k.lower().strip()] = {"loc": k, "lat": None, "lon": None, "count": int(v.get("count", 0)) if v.get("count") else 0}
    return out


# ---------- OSM helpers ----------
def load_osm_graph(cache_path=OSM_CACHE, place_name="Lucknow, Uttar Pradesh, India"):
    if not OSMNX_AVAILABLE:
        raise RuntimeError("osmnx not available")
    if os.path.exists(cache_path):
        try:
            return ox.load_graphml(cache_path)
        except Exception:
            # fallback to re-download
            pass
    G = ox.graph_from_place(place_name, network_type="drive", simplify=True)
    try:
        ox.save_graphml(G, cache_path)
    except Exception:
        pass
    return G


def get_nearest_osm_node(G, lat, lon):
    if not OSMNX_AVAILABLE:
        return None
    try:
        # ox.distance.nearest_nodes expects (graph, X=lon, Y=lat)
        node = ox.distance.nearest_nodes(G, lon, lat)
        return node
    except Exception:
        # fallback linear search over nodes (slow) - try to find nearest node by y/x or latitude/longitude
        best = None
        best_d = float("inf")
        for n, data in G.nodes(data=True):
            nlat = data.get("y") or data.get("lat") or data.get("latitude")
            nlon = data.get("x") or data.get("lon") or data.get("longitude")
            if nlat is None or nlon is None:
                continue
            try:
                d = haversine(float(lat), float(lon), float(nlat), float(nlon))
                if d < best_d:
                    best_d = d
                    best = n
            except Exception:
                continue
        return best


def nodes_to_coords(G, path_nodes):
    coords = []
    for n in path_nodes:
        data = G.nodes[n]
        lat = data.get("y") or data.get("lat") or data.get("latitude")
        lon = data.get("x") or data.get("lon") or data.get("longitude")
        if lat is None or lon is None:
            geom = data.get("geometry")
            if geom is not None:
                try:
                    lat = geom.y
                    lon = geom.x
                except Exception:
                    pass
        if lat is not None and lon is not None:
            coords.append([float(lat), float(lon)])
    return coords


# ---------- small utilities ----------
def detect_column_name(df, candidates):
    """
    Given a pandas DataFrame df and a list of string candidates, return the
    actual column name that matches (case-insensitive) or None.
    (This function avoids importing pandas at module import time in minimal contexts.)
    """
    try:
        cols = {c.lower(): c for c in df.columns}
        for cand in candidates:
            if cand.lower() in cols:
                return cols[cand.lower()]
    except Exception:
        pass
    return None


# ---------- graph creation ----------
def build_knn_graph_from_df(df, k=4):
    """
    Build a simple undirected KNN graph from dataset coordinates.
    Nodes are dataset 'location' values; edges connect k-nearest by haversine distance.
    """
    loc_col = detect_column_name(df, ["location"])
    lat_col = detect_column_name(df, ["latitude", "lat"])
    lon_col = detect_column_name(df, ["longitude", "lon", "lng"])

    if loc_col is None or lat_col is None or lon_col is None:
        raise KeyError("Dataset must have 'location', 'latitude' and 'longitude' columns for KNN fallback")

    nodes = df.drop_duplicates(subset=[loc_col])[[loc_col, lat_col, lon_col]].reset_index(drop=True)
    nodes = nodes.dropna(subset=[lat_col, lon_col])
    coords = nodes[[lat_col, lon_col]].values
    locs = nodes[loc_col].astype(str).tolist()

    G = nx.Graph()
    for idx, row in nodes.iterrows():
        loc = str(row[loc_col]).strip()
        G.add_node(loc, latitude=float(row[lat_col]), longitude=float(row[lon_col]))

    n = len(nodes)
    for i in range(n):
        di = []
        for j in range(n):
            if i == j:
                continue
            d_km = haversine(float(coords[i][0]), float(coords[i][1]), float(coords[j][0]), float(coords[j][1]))
            di.append((j, d_km))
        di.sort(key=lambda x: x[1])
        for j, dist_km in di[:k]:
            a = str(locs[i]); b = str(locs[j])
            travel_time_min = (dist_km / 40.0) * 60.0
            G.add_edge(a, b, distance_km=dist_km, weight=travel_time_min)
    return G


def compute_base_travel_time(G):
    """
    Ensure each edge has a 'weight' representing travel time in minutes.
    Supports MultiDiGraph (OSM) and Graphs.
    """
    if G is None:
        return
    # fetch edges robustly
    try:
        if isinstance(G, nx.MultiDiGraph) or isinstance(G, nx.MultiGraph):
            edges = G.edges(keys=True, data=True)
        else:
            edges = G.edges(data=True)
    except Exception:
        edges = G.edges(data=True)

    for edge in edges:
        if len(edge) == 4:
            u, v, k, data = edge
        else:
            u, v, data = edge
        length_m = data.get("length") or data.get("length_m") or None
        if length_m is None:
            # fallback: try to compute from node coords if available
            length_m = 100.0
        maxspeed = data.get("maxspeed", None)
        speed_kmph = 40.0
        if maxspeed:
            try:
                if isinstance(maxspeed, (list, tuple)):
                    maxspeed = maxspeed[0]
                speed_kmph = float(str(maxspeed).split()[0])
            except Exception:
                speed_kmph = 40.0
        if speed_kmph <= 0:
            speed_kmph = 40.0
        travel_time_min = (length_m / 1000.0) / speed_kmph * 60.0
        data["base_travel_time_min"] = travel_time_min
        data["weight"] = data.get("weight", travel_time_min)


def apply_traffic_to_graph(G, df, locs_meta):
    """
    Adjust weights on graph edges based on nearby location traffic (simple heuristic).
    locs_meta: list of {location, latitude, longitude, num_lanes, capacity_per_lane} dicts
    """
    if G is None:
        return
    # compute latest avg traffic per location (mean of last 24 rows per location)
    try:
        latest = df.sort_values("date_time").groupby("location").tail(24).groupby("location")["traffic_volume"].mean().to_dict()
    except Exception:
        latest = {}
    capacity = {}
    for m in locs_meta:
        cap = (m.get("num_lanes") or 1) * (m.get("capacity_per_lane") or 1800)
        capacity[m["location"]] = cap

    compute_base_travel_time(G)

    # create mapping
    loc_coords = {m["location"]:(float(m["latitude"]), float(m["longitude"])) for m in locs_meta}

    # iterate edges
    try:
        if isinstance(G, nx.MultiDiGraph) or isinstance(G, nx.MultiGraph):
            edges = G.edges(keys=True, data=True)
        else:
            edges = G.edges(data=True)
    except Exception:
        edges = G.edges(data=True)

    for edge in edges:
        if len(edge) == 4:
            u, v, k, data = edge
        else:
            u, v, data = edge

        # find midpoint coords
        try:
            ulat = G.nodes[u].get("y") or G.nodes[u].get("lat") or G.nodes[u].get("latitude")
            ulon = G.nodes[u].get("x") or G.nodes[u].get("lon") or G.nodes[u].get("longitude")
            vlat = G.nodes[v].get("y") or G.nodes[v].get("lat") or G.nodes[v].get("latitude")
            vlon = G.nodes[v].get("x") or G.nodes[v].get("lon") or G.nodes[v].get("longitude")
        except Exception:
            ulat = ulon = vlat = vlon = None

        if None in (ulat, ulon, vlat, vlon):
            data["weight"] = data.get("base_travel_time_min", data.get("weight", 1.0))
            continue

        midlat = (float(ulat) + float(vlat)) / 2.0
        midlon = (float(ulon) + float(vlon)) / 2.0

        # find closest dataset location
        best_loc = None
        best_d = float("inf")
        for loc, (llat, llon) in loc_coords.items():
            d = haversine(midlat, midlon, llat, llon)
            if d < best_d:
                best_d = d
                best_loc = loc

        traffic = latest.get(best_loc, 0)
        cap = capacity.get(best_loc, 1800)
        congestion = min(1.0, traffic / float(max(1, cap)))
        reduction = 0.4 * congestion
        base_time = data.get("base_travel_time_min", data.get("weight", 1.0))
        data["weight"] = base_time * (1.0 + reduction)


# ---------- public build_graph ----------
def build_graph(df):
    """
    Build and return a graph ready for routing.
    Attempts OSMnx graph (cached) then falls back to KNN graph derived from dataset coords.
    """
    # prepare location metadata from df
    try:
        locs_meta = df.drop_duplicates(subset=["location"])[["location","latitude","longitude","num_lanes","capacity_per_lane"]].to_dict(orient="records")
    except Exception:
        # fallback simpler meta if column names differ
        try:
            locs_meta = df.drop_duplicates(subset=["location"])[["location","latitude","longitude"]].to_dict(orient="records")
            for m in locs_meta:
                m["num_lanes"] = 1
                m["capacity_per_lane"] = 1800
        except Exception:
            locs_meta = []

    # try OSMnx
    if OSMNX_AVAILABLE:
        try:
            G = load_osm_graph()
            compute_base_travel_time(G)
            apply_traffic_to_graph(G, df, locs_meta)
            print("Routing: Using OSM graph")
            return G
        except Exception as e:
            print("Routing OSM error:", e)
            # continue to fallback

    # fallback KNN graph built from dataset coordinates
    try:
        G = build_knn_graph_from_df(df)
        print("Routing: Using KNN fallback graph")
        return G
    except Exception as e:
        print("Routing fallback error:", e)
        # final fallback: empty graph
        return nx.Graph()


# ---------- map dataset location -> nearest OSM node (helper) ----------
def get_nearest_osm_node_for_location(G, df, location_name):
    """
    Given a dataset location string, find latitude/longitude and nearest OSM node.
    Returns node id or None.
    """
    try:
        # find representative lat/lon from dataset
        row = df[df["location"] == location_name]
        if row.empty:
            # try normalized match
            row = df[df["location"].str.strip().str.lower() == str(location_name).strip().lower()]
            if row.empty:
                return None
        lat = float(row["latitude"].iloc[0]); lon = float(row["longitude"].iloc[0])
        return get_nearest_osm_node(G, lat, lon)
    except Exception:
        return None


# ---------- main compute_route_coords (exposed) ----------
def compute_route_coords(df, G, src_loc, dst_loc, max_osm_node_distance_km=1.0):
    """
    Return dict with:
      - coords: list of [lat,lon]
      - used_osm: bool
      - src_matched/dst_matched: dataset location entries (lat/lon)
      - path_nodes: if OSM used
      - error: optional message
    """
    debug = {"coords": [], "src_in": src_loc, "dst_in": dst_loc, "used_osm": False, "path_nodes": None, "error": None}

    try:
        # exact match lookup in dataset for lat/lon
        # prefer exact match; if not found, try case-insensitive match
        def find_coords(name):
            try:
                sub = df[df["location"] == name]
                if sub.empty:
                    sub = df[df["location"].astype(str).str.strip().str.lower() == str(name).strip().lower()]
                    if sub.empty:
                        return None, None
                return float(sub["latitude"].iloc[0]), float(sub["longitude"].iloc[0])
            except Exception:
                return None, None

        s_lat, s_lon = find_coords(src_loc)
        d_lat, d_lon = find_coords(dst_loc)

        debug["src_matched"] = {"location": src_loc, "lat": s_lat, "lon": s_lon}
        debug["dst_matched"] = {"location": dst_loc, "lat": d_lat, "lon": d_lon}

        if s_lat is None or d_lat is None:
            debug["error"] = "missing coordinates for source or destination in dataset"
            return debug

        # try OSM if available
        if OSMNX_AVAILABLE and G is not None:
            try:
                src_node = get_nearest_osm_node(G, s_lat, s_lon)
                dst_node = get_nearest_osm_node(G, d_lat, d_lon)
                debug["src_node"] = src_node
                debug["dst_node"] = dst_node
                if src_node is not None and dst_node is not None:
                    # compute distances between dataset point and OSM node coords (optional safety)
                    try:
                        n1 = G.nodes[src_node]; n2 = G.nodes[dst_node]
                        n1lat = n1.get("y") or n1.get("lat") or n1.get("latitude")
                        n1lon = n1.get("x") or n1.get("lon") or n1.get("longitude")
                        n2lat = n2.get("y") or n2.get("lat") or n2.get("latitude")
                        n2lon = n2.get("x") or n2.get("lon") or n2.get("longitude")
                        dist1 = haversine(s_lat, s_lon, float(n1lat), float(n1lon)) if (n1lat is not None and n1lon is not None) else None
                        dist2 = haversine(d_lat, d_lon, float(n2lat), float(n2lon)) if (n2lat is not None and n2lon is not None) else None
                    except Exception:
                        dist1 = dist2 = None

                    ok1 = (dist1 is None) or (dist1 <= max_osm_node_distance_km)
                    ok2 = (dist2 is None) or (dist2 <= max_osm_node_distance_km)

                    if ok1 and ok2:
                        try:
                            path_nodes = nx.shortest_path(G, src_node, dst_node, weight="weight")
                            coords = nodes_to_coords(G, path_nodes)
                            if coords:
                                debug["coords"] = coords
                                debug["used_osm"] = True
                                debug["path_nodes"] = path_nodes
                                debug["node_distance_km"] = {"src": dist1, "dst": dist2}
                                return debug
                        except Exception as e:
                            debug["error"] = f"OSM shortest_path failed: {e}"
                    else:
                        debug["error"] = f"OSM nearest-node too far for src/dst (km): {dist1}, {dist2} - falling back"
            except Exception as e:
                debug["error"] = f"OSM node lookup/routing failed: {e}"

        # fallback to straight-line between dataset coords
        debug["coords"] = [[float(s_lat), float(s_lon)], [float(d_lat), float(d_lon)]]
        debug["used_osm"] = False
        return debug

    except Exception as e:
        debug["error"] = "Unhandled routing exception: " + str(e) + "\n" + traceback.format_exc()
        return debug
