import os
import sqlite3
import pandas as pd

def run_queries():
    os.makedirs("outputs", exist_ok=True)
    db_path = "data/care.db"
    if not os.path.exists(db_path):
        print("Database data/care.db not found. Build it first with python3 build_db.py")
        return

    conn = sqlite3.connect(db_path)
    
    with open("queries.sql", "r") as f:
        sql_text = f.read()

    blocks = sql_text.split("-- ")
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        lines = block.split("\n")
        q_name = lines[0].split()[0]
        q_sql = "\n".join(lines[1:]).strip().rstrip(";")
        
        if q_sql:
            df = pd.read_sql_query(q_sql, conn)
            print(f"{q_name} ({len(df)}, {len(df.columns)})")
            
    conn.close()

if __name__ == "__main__":
    run_queries()
    
