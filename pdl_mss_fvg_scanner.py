def load_trades() -> pd.DataFrame:
    if os.path.exists(TRADES_FILE):
        try:
            df = pd.read_csv(TRADES_FILE)
            for col in TRADE_COLUMNS:
                if col not in df.columns:
                    df[col] = ""
            for col in ("symbol", "open_time", "close_time", "fvg_zone", "status", "notes"):
                if col in df.columns:
                    df[col] = df[col].fillna("").astype(str)
            for col in ("pdl", "pdh", "entry", "stop_loss", "target_pdh", "rr_ratio", "exit_price", "pnl_pct"):
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
            return df[TRADE_COLUMNS]
        except Exception:
            pass
    return pd.DataFrame(columns=TRADE_COLUMNS)
