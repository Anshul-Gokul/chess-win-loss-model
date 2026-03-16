"""Streamlit dashboard for live chess win probability prediction.

Displays real-time win/draw/loss probabilities for a Lichess game,
with a probability history chart and game metadata.
"""

import time

import plotly.graph_objects as go
import requests
import streamlit as st

# --- Page config ---
st.set_page_config(
    page_title="Chess Win Predictor",
    page_icon="♟️",
    layout="wide",
)

# --- Constants ---
API_BASE = "http://localhost:8000"
POLL_INTERVAL = 3  # seconds


def main():
    st.title("♟️ Chess Win / Draw / Loss Predictor")
    st.markdown("Enter a **Lichess game URL** or game ID to see real-time win probabilities.")

    # --- Sidebar ---
    with st.sidebar:
        st.header("Settings")
        api_url = st.text_input("API URL", value=API_BASE)
        poll_interval = st.slider("Refresh interval (seconds)", 1, 15, POLL_INTERVAL)
        auto_refresh = st.checkbox("Auto-refresh (live games)", value=False)
        use_fen = st.checkbox("Input FEN instead of URL", value=False)

        # Health check
        try:
            health = requests.get(f"{api_url}/health", timeout=5).json()
            st.success(f"API: {health['status']}")
            st.info(f"Model loaded: {health['model_loaded']}")
            st.info(f"Engine: {health['engine_available']}")
        except Exception:
            st.error("Cannot reach API server. Is it running?")

    # --- Main input ---
    col_input, _ = st.columns([3, 1])

    with col_input:
        if use_fen:
            fen_input = st.text_input(
                "FEN",
                value="rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
                placeholder="Paste FEN string...",
            )
            game_input = None
        else:
            game_input = st.text_input(
                "Lichess URL or Game ID",
                placeholder="https://lichess.org/XXXXXXXX or XXXXXXXX",
            )
            fen_input = None

    predict_clicked = st.button("🔍 Predict", type="primary", use_container_width=True)

    # --- State ---
    if "history" not in st.session_state:
        st.session_state.history = []

    # --- Prediction ---
    if predict_clicked or (auto_refresh and (game_input or fen_input)):
        try:
            if use_fen and fen_input:
                resp = requests.post(
                    f"{api_url}/predict",
                    json={"fen": fen_input},
                    timeout=30,
                )
            elif game_input:
                if auto_refresh:
                    resp = requests.get(
                        f"{api_url}/predict/live",
                        params={"url": game_input},
                        timeout=30,
                    )
                else:
                    resp = requests.post(
                        f"{api_url}/predict",
                        json={"lichess_url": game_input},
                        timeout=30,
                    )
            else:
                st.warning("Please enter a Lichess URL, game ID, or FEN.")
                return

            if resp.status_code != 200:
                st.error(f"API Error ({resp.status_code}): {resp.json().get('detail', resp.text)}")
                return

            data = resp.json()

            # Handle live vs single prediction response
            if "prediction" in data:
                pred = data["prediction"]
                history = data.get("history", [])
                is_over = data.get("is_game_over", False)
                final = data.get("final_result")
            else:
                pred = data
                history = []
                is_over = False
                final = None

            # --- Display results ---
            _render_prediction(pred, history, is_over, final)

        except requests.exceptions.ConnectionError:
            st.error("Cannot connect to API server. Make sure it's running on the configured URL.")
        except Exception as e:
            st.error(f"Error: {e}")

    # Auto-refresh loop
    if auto_refresh and game_input:
        time.sleep(poll_interval)
        st.rerun()


def _render_prediction(pred: dict, history: list, is_over: bool, final: str | None):
    """Render prediction results in the dashboard."""
    meta = pred.get("metadata", {})

    # --- Game info header ---
    if meta.get("white_player") or meta.get("black_player"):
        wp = meta.get("white_player", "?")
        bp = meta.get("black_player", "?")
        wr = meta.get("white_rating", "?")
        br = meta.get("black_rating", "?")
        st.subheader(f"⬜ {wp} ({wr}) vs ⬛ {bp} ({br})")

    if is_over and final:
        st.success(f"Game Over: **{final}**")
    elif meta.get("status") not in (None, "unknown", "started", "created"):
        st.info(f"Game status: {meta.get('status')}")

    # --- Probability bars ---
    st.markdown("### Win Probabilities")
    col1, col2, col3 = st.columns(3)

    w_prob = pred["white_win_prob"]
    d_prob = pred["draw_prob"]
    b_prob = pred["black_win_prob"]

    with col1:
        st.metric("⬜ White Win", f"{w_prob:.1%}")
        st.progress(w_prob)

    with col2:
        st.metric("🤝 Draw", f"{d_prob:.1%}")
        st.progress(d_prob)

    with col3:
        st.metric("⬛ Black Win", f"{b_prob:.1%}")
        st.progress(b_prob)

    # Prediction badge
    result = pred["predicted_result"]
    confidence = pred["confidence"]
    st.markdown(f"**Predicted: {result}** (confidence: {confidence:.1%})")

    # --- Probability gauge chart ---
    fig = go.Figure(
        go.Bar(
            x=[w_prob, d_prob, b_prob],
            y=["White Win", "Draw", "Black Win"],
            orientation="h",
            marker_color=["#f0f0f0", "#888888", "#333333"],
            text=[f"{w_prob:.1%}", f"{d_prob:.1%}", f"{b_prob:.1%}"],
            textposition="inside",
            textfont=dict(size=16, color=["black", "white", "white"]),
        )
    )
    fig.update_layout(
        height=180,
        margin=dict(l=0, r=0, t=10, b=10),
        xaxis=dict(range=[0, 1], tickformat=".0%"),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, use_container_width=True)

    # --- Probability history chart ---
    if history and len(history) > 1:
        st.markdown("### Probability Over Time")
        moves = [h["move_number"] for h in history]
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Scatter(
            x=moves,
            y=[h["white_win_prob"] for h in history],
            name="White Win",
            line=dict(color="#e0e0e0", width=2),
            fill="tozeroy",
            fillcolor="rgba(224,224,224,0.3)",
        ))
        fig_hist.add_trace(go.Scatter(
            x=moves,
            y=[h["draw_prob"] for h in history],
            name="Draw",
            line=dict(color="#888888", width=2),
        ))
        fig_hist.add_trace(go.Scatter(
            x=moves,
            y=[h["black_win_prob"] for h in history],
            name="Black Win",
            line=dict(color="#333333", width=2),
            fill="tozeroy",
            fillcolor="rgba(51,51,51,0.3)",
        ))
        fig_hist.update_layout(
            height=300,
            yaxis=dict(range=[0, 1], tickformat=".0%"),
            xaxis_title="Move Number",
            yaxis_title="Probability",
            margin=dict(l=0, r=0, t=10, b=40),
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    # --- Game details ---
    col_meta, col_feat = st.columns(2)

    with col_meta:
        st.markdown("### Game Details")
        details = {
            "FEN": meta.get("fen", "N/A"),
            "Move": meta.get("move_number", "?"),
            "Side to move": meta.get("side_to_move", "?"),
            "Time control": meta.get("time_control", "N/A"),
            "Speed": meta.get("speed", "N/A"),
            "Last move": meta.get("last_move", "N/A"),
            "White clock": f"{meta['white_clock']:.0f}s" if meta.get("white_clock") else "N/A",
            "Black clock": f"{meta['black_clock']:.0f}s" if meta.get("black_clock") else "N/A",
        }
        for k, v in details.items():
            st.text(f"{k}: {v}")

    with col_feat:
        st.markdown("### Key Features")
        feats = pred.get("features_summary", {})
        if feats:
            for k, v in feats.items():
                st.text(f"{k}: {v}")

    # --- Latency ---
    latency = pred.get("latency_ms", 0)
    engine_eval = pred.get("engine_eval")
    footer = f"Latency: {latency:.0f}ms"
    if engine_eval is not None:
        footer += f" | Engine eval: {engine_eval/100:.2f}"
    st.caption(footer)


if __name__ == "__main__":
    main()
