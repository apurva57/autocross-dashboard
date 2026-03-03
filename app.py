import re
import time
import requests
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from bs4 import BeautifulSoup

URL_DEFAULT = "https://autox.lscbmwcca.org/"

# -----------------------------
# Regex + parsing helpers
# -----------------------------
RUN_RE = re.compile(r"^(?P<time>\d+\.\d+)(?:\+(?P<extra>.+))?$")
YEAR_RE = re.compile(r"^(19|20)\d{2}$")

def parse_run(token: str):
    """
    Token examples:
      '57.430+1'   -> time=57.430, cones=1, status='ok'
      '61.301+dnf' -> time=61.301, cones=0, status='dnf'
      '60.924'     -> time=60.924, cones=0, status='ok'
    """
    token = token.strip()
    m = RUN_RE.match(token)
    if not m:
        return None

    t = float(m.group("time"))
    extra = m.group("extra")

    cones = 0
    status = "ok"
    if extra:
        extra = extra.strip().lower()
        if extra.isdigit():
            cones = int(extra)
        elif extra in ("dnf", "off"):
            status = extra
        else:
            status = extra  # keep unknown tags visible

    return {"time": t, "cones": cones, "status": status, "raw": token}

def html_to_text_lines(html: str):
    """
    Extract text from HTML and keep it line-based.
    """
    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text("\n")
    lines = [ln.strip() for ln in text.splitlines()]
    return [ln for ln in lines if ln]

# -----------------------------
# New scraper for "block per driver" layout
# -----------------------------
def scrape_event(url: str) -> pd.DataFrame:
    r = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    lines = html_to_text_lines(r.text)

    generated = ""
    for ln in lines[:80]:
        if "Generated:" in ln:
            generated = ln.strip()
            break

    rows = []
    current_class = None
    run_count = 10  # default

    class_header_re = re.compile(r"^([a-z])\s+-\s+'.*?'\s+-\s+Total Entries:", re.IGNORECASE)
    place_only_re = re.compile(r"^\d+(?:T)?$")   # e.g. 1 or 1T
    carnum_re = re.compile(r"^\d+$")
    run_header_re = re.compile(r"^Run\s+\d+$", re.IGNORECASE)

    i = 0
    while i < len(lines):
        ln = lines[i].strip()

        # Detect class header + number of run headers
        m = class_header_re.match(ln)
        if m:
            current_class = m.group(1).lower()

            # Count "Run N" headers in the next lines (usually 1..10)
            lookahead = lines[i:i+120]
            nums = []
            for x in lookahead:
                x = x.strip()
                if run_header_re.match(x):
                    mm = re.search(r"(\d+)$", x)
                    if mm:
                        nums.append(int(mm.group(1)))
            if nums:
                run_count = max(nums)

        # Driver block start looks like:
        # place
        # car_num
        # name
        # car_desc
        # color
        # run1
        # run2
        # ...
        if place_only_re.match(ln):
            # Ensure we have enough lines for at least place+car+name+car+color
            if i + 4 < len(lines):
                place = lines[i].strip()
                car_num = lines[i+1].strip()

                if not carnum_re.match(car_num):
                    i += 1
                    continue

                name = lines[i+2].strip()
                car_desc = lines[i+3].strip()
                color = lines[i+4].strip()

                # Next run_count lines are typically run tokens (but we validate with RUN_RE)
                run_tokens = []
                j = i + 5
                for _ in range(run_count):
                    if j >= len(lines):
                        break
                    tok = lines[j].strip()
                    if RUN_RE.match(tok):
                        run_tokens.append(tok)
                    j += 1

                parsed_runs = [parse_run(t) for t in run_tokens]
                parsed_runs = [rr for rr in parsed_runs if rr is not None]

                ok_times = [rr["time"] for rr in parsed_runs if rr["status"] == "ok"]
                best_time = min(ok_times) if ok_times else np.nan
                total_cones = sum(rr["cones"] for rr in parsed_runs if rr["status"] == "ok")
                total_dnfs = sum(1 for rr in parsed_runs if rr["status"] == "dnf")
                total_offs = sum(1 for rr in parsed_runs if rr["status"] == "off")

                rows.append({
                    "class": current_class,
                    "place": place,
                    "car_num": car_num,
                    "name": name,
                    "car_desc": car_desc,
                    "color": color,
                    "best_time": best_time,
                    "total_cones": total_cones,
                    "dnfs": total_dnfs,
                    "offs": total_offs,
                    "runs": parsed_runs,
                })

                # Jump forward past this driver block
                i = j
                continue

        i += 1

    df = pd.DataFrame(rows)
    df.attrs["generated"] = generated
    return df

def expand_runs(df: pd.DataFrame, cone_seconds: float = 2.0) -> pd.DataFrame:
    """
    One row per run, for plotting.
    """
    records = []
    for _, row in df.iterrows():
        runs = row["runs"]
        for idx, rr in enumerate(runs, start=1):
            records.append({
                "car_num": row["car_num"],
                "name": row["name"],
                "class": row["class"],
                "run": idx,
                "time": rr["time"],
                "cones": rr["cones"],
                "status": rr["status"],
                "raw": rr["raw"],
                "corrected_time": rr["time"] + cone_seconds * rr["cones"] if rr["status"] == "ok" else np.nan,
            })
    return pd.DataFrame.from_records(records)

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Autocross Leaderboard", layout="wide")

st.title("🏁 Autocross Leaderboard Dashboard")

with st.sidebar:
    st.header("Settings")
    url = st.text_input("Results URL", value=URL_DEFAULT)

    refresh = st.checkbox("Auto-refresh", value=False)
    refresh_seconds = st.slider("Refresh interval (seconds)", 10, 300, 60, step=10)

    cone_seconds = st.number_input("Seconds per cone (for corrected time)", value=2.0, min_value=0.0, step=0.5)

    st.divider()
    st.subheader("Filter")
    filter_mode = st.radio("Choose friends by:", ["Name", "Car #"], horizontal=True)
    friends_input = st.text_area(
        "Enter your friends (one per line)",
        placeholder="Examples:\nApurva\nBrandon\n\nor\n721\n96\n69",
        height=160
    )

    only_ok_runs_for_cones = st.checkbox("Count cones only on OK runs", value=True)
    show_all_drivers = st.checkbox("Show all drivers (ignore friends filter)", value=False)

def rerun_loop():
    if refresh:
        time.sleep(refresh_seconds)
        st.rerun()

# Load data
try:
    df = scrape_event(url)
except Exception as e:
    st.error(f"Failed to fetch/parse results: {e}")
    st.stop()

generated = df.attrs.get("generated", "")
if generated:
    st.caption(generated)

if df.empty:
    st.warning("No driver rows found. The site format might have changed or the page is empty.")
    rerun_loop()
    st.stop()

# Friends filter
friends = [x.strip() for x in friends_input.splitlines() if x.strip()]
df_view = df.copy()

if not show_all_drivers and friends:
    if filter_mode == "Name":
        mask = False
        for f in friends:
            mask = mask | df_view["name"].str.contains(re.escape(f), case=False, na=False)
        df_view = df_view[mask]
    else:
        friends_set = set(friends)
        df_view = df_view[df_view["car_num"].astype(str).isin(friends_set)]

if df_view.empty:
    st.warning("No matches for that friends list. Try switching Name/Car #, or paste car numbers exactly.")
    st.dataframe(df[["car_num", "name", "class", "car_desc", "color"]].sort_values(["class", "car_num"]).reset_index(drop=True))
    rerun_loop()
    st.stop()

runs_long = expand_runs(df_view, cone_seconds=float(cone_seconds))

# Cones aggregation
if only_ok_runs_for_cones:
    cones_by_driver = runs_long[runs_long["status"] == "ok"].groupby(["car_num", "name"], as_index=False)["cones"].sum()
else:
    cones_by_driver = runs_long.groupby(["car_num", "name"], as_index=False)["cones"].sum()

# Best corrected time per driver
best_corrected = (
    runs_long[runs_long["status"] == "ok"]
    .groupby(["car_num", "name"], as_index=False)["corrected_time"]
    .min()
    .rename(columns={"corrected_time": "best_corrected_time"})
)

summary = (
    df_view[["class", "place", "car_num", "name", "car_desc", "color", "best_time", "dnfs", "offs"]]
    .merge(cones_by_driver, on=["car_num", "name"], how="left")
    .merge(best_corrected, on=["car_num", "name"], how="left")
)

# Leaderboards
col1, col2 = st.columns(2)

with col1:
    st.subheader("🏆 Best Raw Time Leaderboard")
    lb = summary.sort_values("best_time", ascending=True).reset_index(drop=True)
    st.dataframe(
        lb[["class", "car_num", "name", "best_time", "cones", "dnfs", "offs", "car_desc", "color"]],
        use_container_width=True
    )

with col2:
    st.subheader("🚧 Cone Champion Leaderboard")
    cb = summary.sort_values("cones", ascending=False).reset_index(drop=True)
    st.dataframe(
        cb[["class", "car_num", "name", "cones", "best_time", "dnfs", "offs", "car_desc", "color"]],
        use_container_width=True
    )

st.subheader("⏱️ Best Corrected Time Leaderboard (time + cones * seconds)")
ct = summary.sort_values("best_corrected_time", ascending=True).reset_index(drop=True)
st.dataframe(
    ct[["class", "car_num", "name", "best_corrected_time", "cones", "car_desc", "color"]],
    use_container_width=True
)

# Charts
st.subheader("📈 Run-by-run graphs")

drivers = summary[["car_num", "name"]].drop_duplicates()
driver_labels = [f'{r.car_num} — {r.name}' for r in drivers.itertuples(index=False)]
selected = st.multiselect("Select drivers to plot", driver_labels, default=driver_labels)

if selected:
    chosen_car_nums = [s.split(" — ")[0].strip() for s in selected]
    plot_df = runs_long[runs_long["car_num"].astype(str).isin(chosen_car_nums)].copy()
    plot_df.sort_values(["car_num", "run"], inplace=True)

    # Raw time plot (OK runs only)
    fig1 = plt.figure()
    for car_num in chosen_car_nums:
        d = plot_df[(plot_df["car_num"].astype(str) == str(car_num)) & (plot_df["status"] == "ok")]
        if d.empty:
            continue
        label_name = drivers[drivers["car_num"].astype(str) == str(car_num)]["name"].iloc[0]
        plt.plot(d["run"], d["time"], marker="o", label=f"{car_num} — {label_name}")
    plt.xlabel("Run #")
    plt.ylabel("Raw time (s)")
    plt.title("Raw time by run (OK runs only)")
    plt.legend()
    st.pyplot(fig1)

    # Corrected time plot
    fig2 = plt.figure()
    for car_num in chosen_car_nums:
        d = plot_df[(plot_df["car_num"].astype(str) == str(car_num)) & (plot_df["status"] == "ok")]
        if d.empty:
            continue
        label_name = drivers[drivers["car_num"].astype(str) == str(car_num)]["name"].iloc[0]
        plt.plot(d["run"], d["corrected_time"], marker="o", label=f"{car_num} — {label_name}")
    plt.xlabel("Run #")
    plt.ylabel("Corrected time (s)")
    plt.title(f"Corrected time by run (cone penalty = {cone_seconds}s)")
    plt.legend()
    st.pyplot(fig2)

with st.expander("Show run-by-run table"):
    st.dataframe(
        runs_long.sort_values(["name", "run"])[["class","car_num","name","run","raw","time","cones","status","corrected_time"]],
        use_container_width=True
    )

rerun_loop()