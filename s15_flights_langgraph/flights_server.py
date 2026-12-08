import seaborn as sns
from mcp.server.fastmcp import FastMCP

# Load seaborn flights dataset (years 1949 to 1960)
FLIGHTS_DF = sns.load_dataset("flights")
MIN_YEAR = int(FLIGHTS_DF["year"].min())
MAX_YEAR = int(FLIGHTS_DF["year"].max())

mcp = FastMCP("FlightsExplorer")


@mcp.tool()
def total_passengers(year: int) -> dict:
    """Return the total number of airline passengers for a given year (1949-1960)."""
    yr = int(year)
    subset = FLIGHTS_DF[FLIGHTS_DF["year"] == yr]
    if subset.empty:
        return {
            "year": yr,
            "error": f"Year {yr} is outside available range ({MIN_YEAR}-{MAX_YEAR}).",
        }

    total = int(subset["passengers"].sum())
    return {
        "year": yr,
        "total_passengers": total,
    }


@mcp.tool()
def busiest_month(year: int) -> dict:
    """Return the busiest month (highest passenger count) for a given year (1949-1960)."""
    yr = int(year)
    subset = FLIGHTS_DF[FLIGHTS_DF["year"] == yr]
    if subset.empty:
        return {
            "year": yr,
            "error": f"Year {yr} is outside available range ({MIN_YEAR}-{MAX_YEAR}).",
        }

    max_idx = subset["passengers"].idxmax()
    month_name = str(subset.loc[max_idx, "month"])
    peak_passengers = int(subset.loc[max_idx, "passengers"])
    return {
        "year": yr,
        "busiest_month": month_name,
        "passengers": peak_passengers,
    }


@mcp.tool()
def growth_pct(year_a: int, year_b: int) -> dict:
    """Return percentage passenger growth from year_a to year_b rounded to 1 decimal place."""
    ya = int(year_a)
    yb = int(year_b)
    sub_a = FLIGHTS_DF[FLIGHTS_DF["year"] == ya]
    sub_b = FLIGHTS_DF[FLIGHTS_DF["year"] == yb]

    if sub_a.empty or sub_b.empty:
        return {
            "year_a": ya,
            "year_b": yb,
            "error": f"One or both years ({ya}, {yb}) are outside available range ({MIN_YEAR}-{MAX_YEAR}).",
        }

    total_a = int(sub_a["passengers"].sum())
    total_b = int(sub_b["passengers"].sum())
    pct = round(((total_b - total_a) / total_a) * 100.0, 1)

    return {
        "year_a": ya,
        "year_b": yb,
        "passengers_a": total_a,
        "passengers_b": total_b,
        "growth_pct": pct,
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
