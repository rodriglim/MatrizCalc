
import streamlit as st
import numpy as np


# CONFIGURAÇÃO
st.set_page_config(
    page_title="MatrizApp",
    page_icon="🟰",
    layout="centered",
    initial_sidebar_state="collapsed"
)


# IDENTIDADE VISUAL
st.markdown("""
<style>
    .stApp {
        background-color: #FDFBF8;
        color: #626B7E;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    h1, h2, h3 {
        color: #C74722 !important;
        font-weight: 800 !important;
    }

    p, label, span, div {
        color: inherit;
    }

    .main-title {
        color: #C74722;
        font-size: 2.5rem;
        font-weight: 850;
        margin-bottom: 0;
    }

    .subtitle {
        color: #C74722;
        font-size: 1rem;
        font-weight: 700;
        letter-spacing: 2px;
        margin-bottom: 25px;
    }

    .section-title {
        color: #C74722;
        font-size: 1.15rem;
        font-weight: 800;
        margin-bottom: 12px;
    }

    .result-card {
        background: #FFF4ED;
        border: 1px solid #F0D8C9;
        border-radius: 16px;
        padding: 18px;
        text-align: center;
        margin-bottom: 12px;
    }

    .result-label {
        color: #C74722;
        font-size: 0.9rem;
        font-weight: 700;
    }

    .result-value {
        color: #A93618;
        font-size: 1.5rem;
        font-weight: 800;
        margin-top: 5px;
    }

    /* BOTÕES */
    .stButton > button,
    .stFormSubmitButton > button {
        background-color: #C74722 !important;
        color: #FFFFFF !important;
        border: 1px solid #C74722 !important;
        border-radius: 12px;
        font-weight: 700;
        padding: 10px 22px;
        transition: 0.2s;
    }

    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        background-color: #A93618 !important;
        color: #FFFFFF !important;
        border-color: #A93618 !important;
    }

    /* CAMPOS DE ENTRADA */
    div[data-testid="stNumberInput"] input {
        background-color: #FFFFFF;
        color: #424B5B !important;
        border: 1px solid #E5DCD2;
        border-radius: 9px;
    }

    /* RÓTULOS DA MATRIZ */
    div[data-testid="stNumberInput"] label {
        color: #626B7E !important;
        font-weight: 700 !important;
        opacity: 1 !important;
    }

    div[data-testid="stNumberInput"] label p {
        color: #626B7E !important;
        font-weight: 700 !important;
    }

    /* MENSAGEM DE SUCESSO */
    .success-message {
        background: #FFF0E8;
        color: #A93618;
        border: 1px solid #F0D2C2;
        border-radius: 10px;
        padding: 12px;
        font-weight: 700;
        text-align: center;
        margin: 15px 0;
    }

    /* RODAPÉ */
    .footer {
        text-align: center;
        color: #8B8790;
        font-size: 0.85rem;
        margin-top: 35px;
        padding: 15px;
    }

    [data-testid="stExpander"] {
        background: #FFFFFF;
        border: 1px solid #E9E1D8;
        border-radius: 12px;
    }

    /* RESPONSIVIDADE */
    @media (max-width: 640px) {
        .main-title {
            font-size: 1.8rem;
        }

        .result-card {
            padding: 14px;
        }
    }
</style>
""", unsafe_allow_html=True)


# FUNÇÕES DE FORMATAÇÃO
def formatar_numero(numero):
    numero = float(numero)

    if abs(numero - round(numero)) < 1e-10:
        return str(int(round(numero)))

    return f"{numero:.4f}".rstrip("0").rstrip(".")


def formatar_complexo(numero):
    numero = complex(numero)

    parte_real = formatar_numero(numero.real)
    parte_imaginaria = formatar_numero(abs(numero.imag))

    if abs(numero.imag) < 1e-10:
        return parte_real

    sinal = "+" if numero.imag >= 0 else "-"

    return f"{parte_real} {sinal} {parte_imaginaria}i"


# CLASSE DE AUTOVETORES
class Autovetores:

    def __init__(self, matriz):
        matriz = np.asarray(matriz, dtype=complex)

        if matriz.shape != (2, 2):
            raise ValueError("A matriz deve ter formato 2×2.")

        self.matriz = matriz
        self._autovalores, self._autovetores = np.linalg.eig(matriz)

    def normalizar(self, vetor):

        vetor = np.asarray(vetor, dtype=complex)

        indices = np.flatnonzero(np.abs(vetor) > 1e-10)

        if len(indices) == 0:
            return vetor.copy()

        vetor_normalizado = vetor / vetor[indices[0]]

        for i, componente in enumerate(vetor_normalizado):

            if abs(componente.real) < 1e-10:
                vetor_normalizado[i] = complex(
                    0.0, componente.imag
                )

            if abs(componente.imag) < 1e-10:
                vetor_normalizado[i] = complex(
                    componente.real, 0.0
                )

        return vetor_normalizado

    def calcular(self):

        vetores_normalizados = np.column_stack([
            self.normalizar(self._autovetores[:, i])
            for i in range(2)
        ])

        return self._autovalores, vetores_normalizados

    def verificar(self, vetor, autovalor):

        residuo = (
            self.matriz @ vetor - autovalor * vetor
        )

        return bool(np.max(np.abs(residuo)) < 1e-8)


# CABEÇALHO
st.markdown(
    '<div class="main-title">MatrizApp</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">MATEMÁTICA APLICADA À ECONOMIA</div>',
    unsafe_allow_html=True
)

st.markdown("""
<p style="color:#626B7E; font-size:1rem;">
Calculadora de autovalores e autovetores de matrizes 2×2.
</p>
""", unsafe_allow_html=True)

st.markdown("---")


# ENTRADA DA MATRIZ
st.markdown(
    '<div class="section-title">Insira os elementos da matriz</div>',
    unsafe_allow_html=True
)

with st.container(border=True):

    st.markdown("### Matriz A")

    with st.form("matriz_form"):

        col1, col2 = st.columns(2)

        with col1:

            a = st.number_input(
                "a₁₁",
                value=None,
                placeholder="Digite o valor",
                step=1.0,
                format="%.2f"
            )

            c = st.number_input(
                "a₂₁",
                value=None,
                placeholder="Digite o valor",
                step=1.0,
                format="%.2f"
            )

        with col2:

            b = st.number_input(
                "a₁₂",
                value=None,
                placeholder="Digite o valor",
                step=1.0,
                format="%.2f"
            )

            d = st.number_input(
                "a₂₂",
                value=None,
                placeholder="Digite o valor",
                step=1.0,
                format="%.2f"
            )

        calcular = st.form_submit_button(
            "Calcular autovalores e autovetores",
            use_container_width=True
        )


# CÁLCULOS E RESULTADOS
if calcular:

    # VALIDAÇÃO DOS CAMPOS
    if any(valor is None for valor in [a, b, c, d]):

        st.warning(
            "Preencha todos os elementos da matriz antes de calcular."
        )

        st.stop()

    matriz = np.array([
        [a, b],
        [c, d]
    ], dtype=float)

    calculadora = Autovetores(matriz)

    autovalores, autovetores_normalizados = (
        calculadora.calcular()
    )

    # MENSAGEM DE SUCESSO
    st.markdown("""
    <div class="success-message">
        ✓ Cálculos concluídos com sucesso!
    </div>
    """, unsafe_allow_html=True)

    # MATRIZ INFORMADA
    st.markdown(
        '<div class="section-title">Matriz informada</div>',
        unsafe_allow_html=True
    )

    st.latex(
        rf"A = \begin{{pmatrix}}"
        rf"{formatar_numero(a)} & {formatar_numero(b)} \\"
        rf"{formatar_numero(c)} & {formatar_numero(d)}"
        rf"\end{{pmatrix}}"
    )

    # AUTOVALORES
    st.markdown(
        '<div class="section-title">Autovalores (λ)</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">Autovalor λ₁</div>
                <div class="result-value">
                    {formatar_complexo(autovalores[0])}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">Autovalor λ₂</div>
                <div class="result-value">
                    {formatar_complexo(autovalores[1])}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # AUTOVETORES
    st.markdown(
        '<div class="section-title">Autovetores (v)</div>',
        unsafe_allow_html=True
    )

    for i in range(2):

        vetor = autovetores_normalizados[:, i]

        st.markdown(
            f"**Autovetor associado a λ{i+1}:**"
        )

        st.latex(
            rf"v_{i+1} = "
            rf"\begin{{pmatrix}}"
            rf"{formatar_complexo(vetor[0])} \\"
            rf"{formatar_complexo(vetor[1])}"
            rf"\end{{pmatrix}}"
        )

        st.markdown("---")

    # INFORMAÇÕES MATEMÁTICAS
    with st.expander("Ver informações matemáticas"):

        traco = np.trace(matriz)
        determinante = np.linalg.det(matriz)

        st.markdown("**Equação característica**")

        st.latex(
            r"\det(A-\lambda I)=0"
        )

        st.markdown("**Traço da matriz**")

        st.write(formatar_numero(traco))

        st.markdown("**Determinante da matriz**")

        st.write(formatar_numero(determinante))

        st.markdown("**Verificação dos autovetores**")

        for i in range(2):

            vetor = autovetores_normalizados[:, i]

            valido = calculadora.verificar(
                vetor, autovalores[i]
            )

            st.write(
                f"Autovetor {i+1}: "
                f"{'Verificado ✓' if valido else 'Não verificado'}"
            )

        st.markdown(
            "A soma dos autovalores corresponde ao traço "
            "e o produto corresponde ao determinante."
        )


# RODAPÉ
st.markdown("""
<div class="footer">
    <strong style="color:#C74722;">MatrizApp</strong><br>
    João • Mateus • Rodrigo<br>
    Desenvolvido em Python - 2026
</div>
""", unsafe_allow_html=True)
