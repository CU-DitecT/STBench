"""GeoJSON writer that keeps every property exactly as stored.

GDAL's GeoJSON driver turns strings that look like lists (OSM fields such as
"['Σόλωνος', 'Καποδιστρίου']") into JSON arrays, which GDAL then cannot read
back. Serialising with GeoPandas keeps them as strings and writes coordinates
with round-trip-exact float formatting. One feature per line keeps diffs small.
"""
import json


def write_geojson(gdf, path, name):
    gdf = gdf.to_crs(4326)
    collection = json.loads(gdf.to_json(drop_id=True))
    features = collection["features"]
    lines = ['{"type": "FeatureCollection", "name": "%s", "features": [' % name]
    lines += [json.dumps(f, ensure_ascii=False) + ("," if k < len(features) - 1 else "")
              for k, f in enumerate(features)]
    lines.append("]}")
    with open(path, "w", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
