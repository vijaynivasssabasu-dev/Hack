import json
import math
import sqlite3
from pathlib import Path
import pandas as pd
from google import genai
from google.genai import types

client = genai.Client()  # Uses GEMINI_API_KEY from env

class WorkspaceTools:
    def __init__(self, data_dir: str, media_dir: str):
        self.data_dir = Path(data_dir)
        self.media_dir = Path(media_dir)
        self.conn = sqlite3.connect(":memory:")
        self._load_all_csvs()

    def _load_all_csvs(self):
        for csv_file in self.data_dir.glob("*.csv"):
            table_name = csv_file.stem.lower().replace("-", "_").replace(" ", "_")
            df = pd.read_csv(csv_file)
            df.to_sql(table_name, self.conn, index=False, if_exists="replace")

    def list_tables(self) -> str:
        """Returns all available SQL tables and their column names."""
        cur = self.conn.cursor()
        tables = cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        schema = {}
        for (t,) in tables:
            cols = [r[1] for r in cur.execute(f"PRAGMA table_info({t})").fetchall()]
            schema[t] = cols
        return json.dumps(schema, indent=2)

    def run_sql(self, query: str) -> str:
        """Runs a read-only SELECT query against the loaded CSV tables."""
        if not query.strip().lower().startswith(("select", "with")):
            return "Error: Only SELECT / WITH queries are permitted."
        try:
            df = pd.read_sql_query(query, self.conn)
            return df.head(60).to_json(orient="records")
        except Exception as e:
            return f"SQL Error: {e}"

    def inspect_media(self, relative_path: str, question: str) -> str:
        """Uses a VLM to inspect a local image or video and answer a specific visual question."""
        file_path = self.media_dir / relative_path
        if not file_path.exists():
            # Fallback: search by filename inside media_dir
            matches = list(self.media_dir.rglob(Path(relative_path).name))
            if not matches:
                return f"Error: Media file '{relative_path}' not found."
            file_path = matches[0]

        uploaded = client.files.upload(file=str(file_path))
        prompt = (
            f"{question}\n\n"
            "Be strictly factual. Cite exact visible text, product framing, addresses, "
            "or video timestamps (MM:SS) where relevant."
        )
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[uploaded, prompt],
        )
        return resp.text

    def run_math(self, expression: str) -> str:
        """Evaluates a safe Python math expression (supports math.floor, min, max, round)."""
        allowed = {"math": math, "floor": math.floor, "ceil": math.ceil, "round": round, "min": min, "max": max, "sum": sum, "abs": abs}
        try:
            return str(eval(expression, {"__builtins__": {}}, allowed))
        except Exception as e:
            return f"Math Error: {e}"
