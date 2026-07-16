"""Compute statistics for Holdridge Life Zones Analysis"""

import holdridge_life_zones.analysis as analysis

def write_statistics(ds, variable, out_path, y0=2000, y1=2050, y2=2095):
    with open(out_path, "w") as f:
        for (a, b) in [(y0, y1), (y0, y2)]:
            prop = analysis.get_perc_land_change(ds[variable], ds.land_area, ds.landfrac, a, b)
            f.write(f"Proportion changed {a}-{b}:\n")
            for q, name in [(0.05,"5th"),(0.25,"25th"),(0.75,"75th"),(0.95,"95th")]:
                f.write(f"  {name}: {prop.quantile(q, dim='ensemble').values*100:.0f}%\n")
            f.write(f"  Mean: {prop.mean(dim='ensemble').values*100:.0f}%\n")
            f.write(f"  SD: {prop.std(dim='ensemble').values*100:.0f}%\n\n")