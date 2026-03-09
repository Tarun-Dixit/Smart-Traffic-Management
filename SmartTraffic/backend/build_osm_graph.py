# backend/build_osm_graph.py
import os, sys, traceback
os.makedirs("backend/models", exist_ok=True)
CACHE = "backend/models/osm_graph.graphml"

try:
    import osmnx as ox
except Exception as e:
    print("OSMnx import failed:", e)
    sys.exit(1)

place_name = "Lucknow, Uttar Pradesh, India"
print("Starting OSMnx graph download for:", place_name)
print("Cache path will be:", CACHE)

# If a corrupted file exists, remove it first
if os.path.exists(CACHE):
    print("Existing cache found. Removing and re-downloading.")
    try:
        os.remove(CACHE)
    except Exception as e:
        print("Could not remove existing cache:", e)
        # continue; will try to overwrite

try:
    # Download graph (network_type=drive for car routing)
    G = ox.graph_from_place(place_name, network_type="drive", simplify=True)
    print("Download complete. Nodes:", len(G.nodes), "Edges:", len(G.edges))
    try:
        ox.save_graphml(G, CACHE)
        print("Graph saved to:", CACHE)
    except Exception as se:
        print("Warning: graph downloaded but failed to save GraphML:", se)
        # try saving as pickle as fallback
        try:
            import joblib
            joblib.dump(G, "backend/models/osm_graph.pkl")
            print("Graph saved as backend/models/osm_graph.pkl instead.")
        except Exception as e2:
            print("Failed to save graph to disk:", e2)
            traceback.print_exc()
            sys.exit(1)
except Exception as e:
    print("Failed to download OSM graph. Error:")
    traceback.print_exc()
    sys.exit(1)
