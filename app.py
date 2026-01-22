# ============================================================================
# GUI DE SWING TRADING CON STREAMLIT
# ============================================================================
# Archivo: app.py
# 
# Cómo ejecutar:
# 1. Guardar este código como "app.py"
# 2. Abrir terminal en la misma carpeta
# 3. Ejecutar: streamlit run app.py
# 4. Se abrirá automáticamente en tu navegador
# ============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Configuración de la página
st.set_page_config(
    page_title="Swing Trading Analyzer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Título principal
st.title("📈 Swing Trading Analyzer")
st.markdown("### Análisis completo de oportunidades de compra")

# ============================================================================
# SIDEBAR: CONFIGURACIÓN
# ============================================================================

st.sidebar.header("⚙️ Configuración")

# Capital y riesgo
st.sidebar.subheader("💰 Capital y Riesgo")
capital = st.sidebar.number_input(
    "Capital Total (USD)",
    min_value=100.0,
    max_value=1000000.0,
    value=245.0,
    step=50.0
)

riesgo_por_trade_pct = st.sidebar.slider(
    "Riesgo por Trade (%)",
    min_value=0.5,
    max_value=5.0,
    value=2.0,
    step=0.5
)

# Referencias (informativas)
st.sidebar.subheader("📊 Referencias")
score_minimo_ref = st.sidebar.slider(
    "Score Mínimo (referencia)",
    min_value=5,
    max_value=25,
    value=14,
    step=1
)

rr_minimo_ref = st.sidebar.slider(
    "R:R Mínimo (referencia)",
    min_value=1.0,
    max_value=5.0,
    value=2.0,
    step=0.5
)

# Watchlist
st.sidebar.subheader("📋 Watchlist")

watchlist_presets = {
    "Tech": ["AAPL", "MSFT", "NVDA", "AMD", "GOOGL", "META", "TSLA"],
    "Finance": ["JPM", "BAC", "GS", "V", "MA", "WFC"],
    "Healthcare": ["UNH", "JNJ", "PFE", "ABBV", "LLY"],
    "Consumer": ["AMZN", "DIS", "SBUX", "NKE", "MCD"],
    "Mixed": ["AAPL", "MSFT", "NVDA", "JPM", "UNH", "AMZN", "DIS", "TSLA"]
}

preset = st.sidebar.selectbox(
    "Preset de Watchlist",
    options=list(watchlist_presets.keys())
)

# Opción de agregar tickers manualmente
custom_tickers = st.sidebar.text_input(
    "Agregar tickers (separados por coma)",
    placeholder="Ej: AAPL, MSFT, TSLA"
)

# Combinar watchlist
tickers = watchlist_presets[preset].copy()
if custom_tickers:
    custom_list = [t.strip().upper() for t in custom_tickers.split(",")]
    tickers.extend(custom_list)
    tickers = list(set(tickers))  # Eliminar duplicados

st.sidebar.write(f"Total de tickers: **{len(tickers)}**")

# Parámetros de indicadores
st.sidebar.subheader("🔧 Parámetros Técnicos")

with st.sidebar.expander("Configuración Avanzada"):
    ema_rapida = st.number_input("EMA Rápida", value=9, min_value=5, max_value=50)
    ema_media = st.number_input("EMA Media", value=21, min_value=10, max_value=100)
    ema_lenta = st.number_input("EMA Lenta", value=200, min_value=50, max_value=300)
    
    volumen_alto = st.slider("Volumen Alto (multiplicador)", 1.0, 3.0, 1.5, 0.1)
    atr_mult_stop = st.slider("ATR Multiplicador (Stop)", 1.0, 3.0, 1.5, 0.1)
    breakout_max_pct = st.slider("Breakout Fresco Máx (%)", 1.0, 5.0, 2.0, 0.5)

# Botón de análisis
analizar = st.sidebar.button("🚀 EJECUTAR ANÁLISIS", type="primary", use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.info("💡 El análisis puede tardar 1-2 minutos dependiendo de tu watchlist.")

# ============================================================================
# FUNCIONES DE ANÁLISIS
# ============================================================================

@st.cache_data(ttl=3600)  # Cache por 1 hora
def descargar_datos(ticker, periodo="1y"):
    """Descarga datos con cache para evitar repetir descargas"""
    try:
        df = yf.download(ticker, period=periodo, interval="1d", auto_adjust=False, progress=False)
        if df.empty or len(df) < 200:
            return None
        
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        
        return df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    except:
        return None

def calcular_indicadores(df, params):
    """Calcula indicadores técnicos"""
    df = df.copy()
    
    # EMAs
    df["EMA9"] = df["Close"].ewm(span=params["ema_rapida"], adjust=False).mean()
    df["EMA21"] = df["Close"].ewm(span=params["ema_media"], adjust=False).mean()
    df["EMA200"] = df["Close"].ewm(span=params["ema_lenta"], adjust=False).mean()
    
    # ATR
    hl = df["High"] - df["Low"]
    hc = (df["High"] - df["Close"].shift()).abs()
    lc = (df["Low"] - df["Close"].shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(14).mean()
    
    # Volumen relativo
    df["AvgVol"] = df["Volume"].rolling(20).mean()
    df["RelVol"] = df["Volume"] / df["AvgVol"]
    
    # Resistencia
    df["Resistencia"] = df["High"].shift(1).rolling(50).max()
    
    return df

def analizar_ticker(ticker, df, qqq_df, spy_df, config):
    """Analiza un ticker completo"""
    ultimo = df.iloc[-1]
    precio = ultimo["Close"]
    
    if pd.isna(ultimo["EMA200"]) or pd.isna(ultimo["ATR"]):
        return None
    
    # Contexto de mercado
    qqq_alcista = None
    spy_alcista = None
    
    if qqq_df is not None:
        qqq_precio = qqq_df["Close"].iloc[-1]
        qqq_ema21 = qqq_df["EMA21"].iloc[-1]
        qqq_alcista = qqq_precio > qqq_ema21
    
    if spy_df is not None:
        spy_precio = spy_df["Close"].iloc[-1]
        spy_ema21 = spy_df["EMA21"].iloc[-1]
        spy_alcista = spy_precio > spy_ema21
    
    # EMAs
    arriba_ema200 = precio > ultimo["EMA200"]
    arriba_ema9 = precio > ultimo["EMA9"]
    emas_alineadas = (ultimo["EMA9"] > ultimo["EMA21"]) and (ultimo["EMA21"] > ultimo["EMA200"])
    
    # Volumen
    vol_alto = ultimo["RelVol"] > config["volumen_alto"]
    
    # Breakout
    resistencia = ultimo["Resistencia"]
    if pd.notna(resistencia) and resistencia > 0:
        es_breakout = precio > resistencia
        pct_arriba = ((precio / resistencia) - 1) * 100
        breakout_fresco = es_breakout and (pct_arriba < config["breakout_max_pct"])
    else:
        pct_arriba = 0
        breakout_fresco = False
        resistencia = np.nan
    
    # Stop y target
    atr = ultimo["ATR"]
    stop = precio - (config["atr_mult_stop"] * atr)
    riesgo_por_accion = precio - stop
    
    if pd.notna(resistencia) and resistencia > precio:
        target = resistencia
    else:
        target = precio + (2 * riesgo_por_accion)
    
    rr = (target - precio) / riesgo_por_accion if riesgo_por_accion > 0 else 0
    
    # Position sizing
    riesgo_usd = config["capital"] * (config["riesgo_pct"] / 100)
    cantidad = riesgo_usd / riesgo_por_accion if riesgo_por_accion > 0 else 0
    cantidad = min(cantidad, config["capital"] / precio)
    
    # Scoring
    score = 0
    if qqq_alcista: score += 3
    if spy_alcista: score += 3
    if arriba_ema200: score += 4
    if arriba_ema9: score += 2
    if emas_alineadas: score += 3
    if vol_alto: score += 3
    if breakout_fresco: score += 5
    if rr >= 3: score += 4
    elif rr >= 2: score += 2
    
    # Nivel
    if score >= 18:
        nivel = "STRONG_BUY"
    elif score >= 14:
        nivel = "BUY"
    elif score >= 10:
        nivel = "RISKY_BUY"
    else:
        nivel = "NO_BUY"
    
    return {
        "ticker": ticker,
        "price": round(precio, 2),
        "score": score,
        "buy_level": nivel,
        "rr_ratio": round(rr, 2),
        "stop_loss": round(stop, 2),
        "target": round(target, 2),
        "quantity": round(cantidad, 2),
        "position_value": round(cantidad * precio, 2),
        "risk_amount": round(riesgo_usd, 2),
        "above_ema200": arriba_ema200,
        "emas_aligned": emas_alineadas,
        "volume_high": vol_alto,
        "relative_volume": round(ultimo["RelVol"], 2),
        "breakout_fresh": breakout_fresco,
        "breakout_pct": round(pct_arriba, 2),
        "qqq_bullish": qqq_alcista,
        "spy_bullish": spy_alcista,
        "resistance": round(resistencia, 2) if pd.notna(resistencia) else None,
    }

# ============================================================================
# EJECUCIÓN DEL ANÁLISIS
# ============================================================================

if analizar:
    # Configuración
    config = {
        "capital": capital,
        "riesgo_pct": riesgo_por_trade_pct,
        "ema_rapida": ema_rapida,
        "ema_media": ema_media,
        "ema_lenta": ema_lenta,
        "volumen_alto": volumen_alto,
        "atr_mult_stop": atr_mult_stop,
        "breakout_max_pct": breakout_max_pct,
    }
    
    # Progress bar
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Descargar datos
    status_text.text("📥 Descargando datos...")
    datos = {}
    
    total_downloads = len(tickers) + 2  # +2 por QQQ y SPY
    
    for i, ticker in enumerate(tickers):
        df = descargar_datos(ticker)
        if df is not None:
            datos[ticker] = calcular_indicadores(df, config)
        progress_bar.progress((i + 1) / total_downloads)
    
    # Descargar benchmarks
    for benchmark in ["QQQ", "SPY"]:
        df = descargar_datos(benchmark)
        if df is not None:
            datos[benchmark] = calcular_indicadores(df, config)
    
    progress_bar.progress(1.0)
    status_text.text("✅ Datos descargados")
    
    # Analizar
    status_text.text("📊 Analizando tickers...")
    resultados = []
    
    qqq_df = datos.get("QQQ")
    spy_df = datos.get("SPY")
    
    for ticker in tickers:
        if ticker in datos:
            analisis = analizar_ticker(ticker, datos[ticker], qqq_df, spy_df, config)
            if analisis:
                resultados.append(analisis)
    
    status_text.text("✅ Análisis completado!")
    progress_bar.empty()
    
    # Guardar en session state
    st.session_state.resultados = resultados
    st.session_state.datos = datos
    st.session_state.config = config

# ============================================================================
# MOSTRAR RESULTADOS
# ============================================================================

if "resultados" in st.session_state and st.session_state.resultados:
    
    resultados = st.session_state.resultados
    df_completo = pd.DataFrame(resultados).sort_values("score", ascending=False)
    
    # Tabs principales
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Resumen", "📈 Análisis Detallado", "🏆 Top Oportunidades", "📉 Gráficos"])
    
    # ========================================================================
    # TAB 1: RESUMEN
    # ========================================================================
    
    with tab1:
        st.header("Resumen Ejecutivo")
        
        # Métricas principales
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Analizado", len(df_completo))
        
        with col2:
            strong_buy = len(df_completo[df_completo["buy_level"] == "STRONG_BUY"])
            st.metric("STRONG_BUY", strong_buy, delta=f"{strong_buy/len(df_completo)*100:.1f}%")
        
        with col3:
            buy = len(df_completo[df_completo["buy_level"] == "BUY"])
            st.metric("BUY", buy, delta=f"{buy/len(df_completo)*100:.1f}%")
        
        with col4:
            avg_score = df_completo["score"].mean()
            st.metric("Score Promedio", f"{avg_score:.1f}")
        
        st.markdown("---")
        
        # Contexto de mercado
        st.subheader("🌍 Contexto de Mercado")
        
        col1, col2 = st.columns(2)
        
        qqq_bullish = df_completo["qqq_bullish"].iloc[0] if "qqq_bullish" in df_completo.columns else None
        spy_bullish = df_completo["spy_bullish"].iloc[0] if "spy_bullish" in df_completo.columns else None
        
        with col1:
            if qqq_bullish is not None:
                st.success("QQQ: ✅ Alcista" if qqq_bullish else "QQQ: ❌ Bajista")
            else:
                st.info("QQQ: Datos no disponibles")
        
        with col2:
            if spy_bullish is not None:
                st.success("SPY: ✅ Alcista" if spy_bullish else "SPY: ❌ Bajista")
            else:
                st.info("SPY: Datos no disponibles")
        
        st.markdown("---")
        
        # Tabla resumen
        st.subheader("📋 Tabla Resumen")
        
        df_resumen = df_completo[[
            "ticker", "price", "score", "buy_level", "rr_ratio",
            "stop_loss", "target", "quantity", "position_value"
        ]].copy()
        
        # Formatear para mejor visualización
        df_resumen["rr_ratio"] = df_resumen["rr_ratio"].apply(lambda x: f"{x:.2f}:1")
        df_resumen["position_value"] = df_resumen["position_value"].apply(lambda x: f"${x:,.2f}")
        
        st.dataframe(
            df_resumen,
            use_container_width=True,
            height=400,
            hide_index=True
        )
        
        # Botón de descarga
        csv = df_completo.to_csv(index=False)
        st.download_button(
            label="📥 Descargar CSV Completo",
            data=csv,
            file_name=f"swing_trading_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    
    # ========================================================================
    # TAB 2: ANÁLISIS DETALLADO
    # ========================================================================
    
    with tab2:
        st.header("Análisis Detallado por Ticker")
        
        # Selector de ticker
        ticker_seleccionado = st.selectbox(
            "Selecciona un ticker para ver detalles:",
            options=df_completo["ticker"].tolist()
        )
        
        # Obtener datos del ticker
        datos_ticker = df_completo[df_completo["ticker"] == ticker_seleccionado].iloc[0]
        
        # Layout en columnas
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader(f"{ticker_seleccionado} - Información General")
            st.metric("Precio Actual", f"${datos_ticker['price']}")
            st.metric("Score", datos_ticker['score'], delta=datos_ticker['buy_level'])
            st.metric("R:R Ratio", f"{datos_ticker['rr_ratio']}:1")
            
            st.markdown("---")
            
            st.subheader("💰 Gestión de Riesgo")
            st.write(f"**Entrada:** ${datos_ticker['price']}")
            st.write(f"**Stop Loss:** ${datos_ticker['stop_loss']}")
            st.write(f"**Target:** ${datos_ticker['target']}")
            st.write(f"**Cantidad:** {datos_ticker['quantity']} acciones")
            st.write(f"**Valor Posición:** ${datos_ticker['position_value']:,.2f}")
            st.write(f"**Riesgo:** ${datos_ticker['risk_amount']:.2f}")
        
        with col2:
            st.subheader("📊 Señales Técnicas")
            
            # Señales en formato de checklist
            if datos_ticker['qqq_bullish'] or datos_ticker['spy_bullish']:
                st.success("✅ Mercado Alcista")
            else:
                st.error("❌ Mercado Bajista")
            
            if datos_ticker['above_ema200']:
                st.success("✅ Arriba de EMA200")
            else:
                st.warning("⚠️ Debajo de EMA200")
            
            if datos_ticker['emas_aligned']:
                st.success("✅ EMAs Alineadas")
            else:
                st.info("ℹ️ EMAs No Alineadas")
            
            if datos_ticker['volume_high']:
                st.success(f"✅ Volumen Alto ({datos_ticker['relative_volume']:.2f}x)")
            else:
                st.info(f"ℹ️ Volumen Normal ({datos_ticker['relative_volume']:.2f}x)")
            
            if datos_ticker['breakout_fresh']:
                st.success(f"✅ Breakout Fresco ({datos_ticker['breakout_pct']:.2f}%)")
            else:
                st.info("ℹ️ Sin Breakout")
            
            if datos_ticker['resistance']:
                st.write(f"**Resistencia:** ${datos_ticker['resistance']}")
    
    # ========================================================================
    # TAB 3: TOP OPORTUNIDADES
    # ========================================================================
    
    with tab3:
        st.header("🏆 Top 5 Mejores Oportunidades")
        
        for i, row in enumerate(df_completo.head(5).itertuples(), 1):
            with st.expander(f"#{i} - {row.ticker} (Score: {row.score})"):
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Precio", f"${row.price}")
                    st.metric("R:R Ratio", f"{row.rr_ratio}:1")
                
                with col2:
                    st.metric("Stop Loss", f"${row.stop_loss}")
                    st.metric("Target", f"${row.target}")
                
                with col3:
                    st.metric("Cantidad", f"{row.quantity}")
                    st.metric("Valor", f"${row.position_value:,.2f}")
                
                st.markdown("**Señales Activas:**")
                signals = []
                if row.qqq_bullish or row.spy_bullish:
                    signals.append("✅ Mercado alcista")
                if row.above_ema200:
                    signals.append("✅ Arriba EMA200")
                if row.emas_aligned:
                    signals.append("✅ EMAs alineadas")
                if row.volume_high:
                    signals.append(f"✅ Volumen alto ({row.relative_volume}x)")
                if row.breakout_fresh:
                    signals.append(f"✅ Breakout fresco ({row.breakout_pct}%)")
                
                for signal in signals:
                    st.write(signal)
    
    # ========================================================================
    # TAB 4: GRÁFICOS
    # ========================================================================
    
    with tab4:
        st.header("📉 Visualizaciones")
        
        # Distribución de scores
        fig_score = px.histogram(
            df_completo,
            x="score",
            nbins=20,
            title="Distribución de Scores",
            labels={"score": "Score", "count": "Cantidad"},
            color_discrete_sequence=["#1f77b4"]
        )
        st.plotly_chart(fig_score, use_container_width=True)
        
        # Score vs R:R
        fig_scatter = px.scatter(
            df_completo,
            x="score",
            y="rr_ratio",
            color="buy_level",
            size="position_value",
            hover_data=["ticker", "price"],
            title="Score vs R:R Ratio",
            labels={"score": "Score", "rr_ratio": "R:R Ratio"}
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
        
        # Top tickers por score
        top_10 = df_completo.head(10)
        fig_bar = px.bar(
            top_10,
            x="ticker",
            y="score",
            color="buy_level",
            title="Top 10 Tickers por Score",
            labels={"score": "Score", "ticker": "Ticker"}
        )
        st.plotly_chart(fig_bar, use_container_width=True)

else:
    # Pantalla inicial
    st.info("👈 Configura los parámetros en el sidebar y presiona **EJECUTAR ANÁLISIS**")
    
    st.markdown("""
    ### 🚀 Cómo usar esta aplicación:
    
    1. **Configura tu capital y riesgo** en el sidebar
    2. **Selecciona o personaliza tu watchlist**
    3. **Ajusta parámetros técnicos** (opcional)
    4. **Presiona "EJECUTAR ANÁLISIS"**
    5. **Explora los resultados** en las diferentes pestañas
    
    ### 📊 Funcionalidades:
    
    - ✅ Análisis completo de múltiples tickers
    - ✅ Scoring automático de oportunidades
    - ✅ Gestión de riesgo calculada
    - ✅ Visualizaciones interactivas
    - ✅ Exportación a CSV
    - ✅ Análisis detallado por ticker
    
    ### 💡 Tips:
    
    - Los datos se cachean por 1 hora para acelerar análisis repetidos
    - Puedes combinar presets con tickers personalizados
    - Los parámetros avanzados afectan los indicadores técnicos
    """)

# Footer
st.markdown("---")
st.markdown("💡 **Tip:** Los resultados se actualizan cada vez que ejecutas el análisis. Los datos tienen 1 hora de cache.")
st.markdown("📈 **Desarrollado para Swing Trading** | Versión 1.0")