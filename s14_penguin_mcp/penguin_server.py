import argparse
import json
import seaborn as sns
from mcp.server.fastmcp import FastMCP

# Load seaborn penguins dataset and drop rows with missing values
PENGUINS_DF = sns.load_dataset("penguins").dropna().reset_index(drop=True)

# Initialize FastMCP server (host/port used when running over HTTP transport)
try:
    mcp = FastMCP("PenguinExplorer", host="127.0.0.1", port=8000)
except TypeError:
    mcp = FastMCP("PenguinExplorer")
    if hasattr(mcp, "settings"):
        mcp.settings.host = "127.0.0.1"
        mcp.settings.port = 8000


@mcp.tool()
def species_stats(species: str) -> dict:
    """Return sample count, mean bill length (mm), and mean body mass (g) for a penguin species."""
    target = species.strip().lower()
    subset = PENGUINS_DF[PENGUINS_DF["species"].str.lower() == target]
    if subset.empty:
        available = sorted(PENGUINS_DF["species"].unique().tolist())
        return {
            "species": species,
            "error": f"Species '{species}' not found. Available species: {available}",
        }

    canonical_name = str(subset["species"].iloc[0])
    return {
        "species": canonical_name,
        "count": int(len(subset)),
        "mean_bill_length_mm": round(float(subset["bill_length_mm"].mean()), 2),
        "mean_body_mass_g": round(float(subset["body_mass_g"].mean()), 2),
    }


@mcp.tool()
def island_count(island: str) -> dict:
    """Return total penguin count and species breakdown for a given island."""
    target = island.strip().lower()
    subset = PENGUINS_DF[PENGUINS_DF["island"].str.lower() == target]
    if subset.empty:
        available = sorted(PENGUINS_DF["island"].unique().tolist())
        return {
            "island": island,
            "error": f"Island '{island}' not found. Available islands: {available}",
        }

    canonical_island = str(subset["island"].iloc[0])
    species_breakdown = {str(k): int(v) for k, v in subset["species"].value_counts().items()}
    return {
        "island": canonical_island,
        "total_count": int(len(subset)),
        "by_species": species_breakdown,
    }


@mcp.resource("penguins://summary")
def penguins_summary() -> str:
    """Return a JSON summary of the cleaned seaborn penguins dataset."""
    summary = {
        "dataset": "seaborn.penguins (missing rows dropped)",
        "total_penguins": int(len(PENGUINS_DF)),
        "species_counts": {str(k): int(v) for k, v in PENGUINS_DF["species"].value_counts().items()},
        "island_counts": {str(k): int(v) for k, v in PENGUINS_DF["island"].value_counts().items()},
        "overall_mean_bill_length_mm": round(float(PENGUINS_DF["bill_length_mm"].mean()), 2),
        "overall_mean_body_mass_g": round(float(PENGUINS_DF["body_mass_g"].mean()), 2),
    }
    return json.dumps(summary, indent=2)


@mcp.prompt()
def compare_species(species_a: str = "Adelie", species_b: str = "Gentoo") -> str:
    """Prompt template to compare two penguin species using the server's tools and resource."""
    return (
        f"Compare {species_a} and {species_b} penguins using the `species_stats` tool "
        f"and the `penguins://summary` resource. Summarize differences in sample count, "
        f"mean bill length (mm), and mean body mass (g)."
    )


def main():
    parser = argparse.ArgumentParser(description="Penguin MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "http", "streamable-http", "sse"],
        default="stdio",
        help="MCP transport to run (default: stdio)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="HTTP host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="HTTP port (default: 8000)")
    args = parser.parse_args()

    if hasattr(mcp, "settings"):
        mcp.settings.host = args.host
        mcp.settings.port = args.port

    if args.transport == "stdio":
        mcp.run(transport="stdio")
    elif args.transport in {"http", "streamable-http"}:
        try:
            mcp.run(transport="streamable-http")
        except ValueError:
            # Fallback for older MCP SDK versions that only expose 'sse' for HTTP
            mcp.run(transport="sse")
    elif args.transport == "sse":
        mcp.run(transport="sse")


if __name__ == "__main__":
    main()
