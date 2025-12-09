\documentclass[a4paper,12pt]{article}

\usepackage[utf8]{inputenc}
\usepackage[russian]{babel}
\usepackage{amsmath,amssymb,amsthm}
\usepackage{fullpage}
\usepackage{hyperref}
\usepackage{algorithm}
\usepackage{algpseudocode}

\title{Конспект статьи ``The Geometry of Sign Gradient Descent''\\
с акцентом на реализацию знакового метода}
\author{}
\date{}

\begin{document}
\maketitle

\section{Постановка задачи}

Рассматривается задача безусловной оптимизации:
\[
    \min_{x \in \mathbb{R}^d} f(x),
\]
где $f : \mathbb{R}^d \to \mathbb{R}$ --- дифференцируемая и ограниченная снизу функция.

Классический градиентный спуск (GD):
\[
    x_{t+1} = x_t - \alpha_t \nabla f(x_t),
\]
требует передачи и хранения вещественного градиента. В больших нейросетях и распределённой настройке это дорого.

\emph{Знаковые методы} заменяют градиент на его покоординатный знак, существенно уменьшая объём данных и при этом часто сохраняя хорошую сходимость.

\section{Знаковые методы: определения и варианты}

Обозначим
\[
    g_t = \nabla f(x_t), \qquad \text{sign}(g_t)_i = \begin{cases}
        +1, & (g_t)_i > 0,\\
        -1, & (g_t)_i < 0,\\
        0,  & (g_t)_i = 0.
    \end{cases}
\]

\subsection{Базовый знаковый градиентный спуск (signGD)}

Теоретически естественный вариант (как steepest descent в $\ell_\infty$–норме):
\[
    x_{t+1} = x_t - \alpha_t \, \|g_t\|_1 \, \text{sign}(g_t).
\]

Если выбрать постоянный шаг
\[
    \alpha_t = \frac{1}{L_\infty},
\]
то получаем \emph{нормированный} steepest descent:
\[
    x_{t+1} 
    = x_t - \frac{1}{L_\infty} \, \|g_t\|_1 \, \text{sign}(g_t).
\]

На практике этот вариант редко используется в чистом виде, но он важен для теории.

\paragraph{Упрощённое практическое обновление (то, что обычно реализуют):}
\[
    x_{t+1} = x_t - \eta_t \, \text{sign}(g_t),
\]
где $\eta_t$ --- скалярный шаг (learning rate). Это то, что легко реализуется в коде и чаще всего называют \emph{signGD/signSGD} в deep learning.

\subsection{Стохастический вариант (signSGD)}

В стохастическом варианте используется мини-батчевый градиент:
\[
    g_t \approx \nabla f(x_t),
\]
и обновление:
\[
    x_{t+1} = x_t - \eta_t \, \text{sign}(g_t).
\]

Это напрямую реализуется поверх любого SGD: нужно только заменить $g_t$ на $\text{sign}(g_t)$.

\subsection{Связь с Adam}

Оптимизатор Adam использует
\[
    m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t,\qquad
    v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2,
\]
и обновление
\[
    \Delta x_t = - \frac{m_t}{\sqrt{v_t} + \varepsilon}.
\]

Эту дробь можно переписать как
\[
    \frac{m_t}{\sqrt{v_t} + \varepsilon}
    = \gamma_t \, \text{sign}(m_t),
\]
где $\gamma_t$ --- покоординатный положительный множитель. Эксперименты показывают, что если $\gamma_t$ перемешивать или усреднять, качество почти не меняется. Это интерпретируется как то, что \emph{основной вклад вносит знак}, а не точная адаптивная величина шага.

\section{Гладкость и steepest descent (кратко)}

\subsection{Гладкость относительно произвольной нормы}

Пусть дана норма $\|\cdot\|$ на $\mathbb{R}^d$ и её двойственная норма $\|\cdot\|_*$.
Функция $f$ называется $L$–гладкой относительно $\|\cdot\|$, если
\[
    \|\nabla f(x') - \nabla f(x)\|_* \le L \|x' - x\|
    \quad \forall x, x' \in \mathbb{R}^d.
\]

Из этого следует \emph{локальная квадратичная мажорация}:
\[
    f(x') \le f(x) + \langle \nabla f(x), x'-x \rangle
    + \frac{L}{2} \|x'-x\|^2.
\]

Steepest descent (наискорейший спуск) относительно нормы $\|\cdot\|$:
\[
    x_{t+1} \in \arg\min_{x}
    \left\{\langle \nabla f(x_t), x - x_t \rangle 
    + \frac{L}{2}\|x - x_t\|^2 \right\}.
\]

\subsection{SignGD как steepest descent в $\ell_\infty$–норме}

Если выбрать $\|\cdot\|=\|\cdot\|_\infty$, то соответствующее направление steepest descent:
\[
    d_t = \|\nabla f(x_t)\|_1 \, \text{sign}(\nabla f(x_t)),
\]
а шаг:
\[
    x_{t+1} = x_t - \frac{1}{L_\infty} d_t.
\]

\section{Separable smoothness и $\ell_\infty$–гладкость}

\subsection{Separable smoothness}

В ряде работ предполагается, что существуют $l_1,\dots,l_d>0$, такие что:
\[
    f(x') \le f(x) + \langle \nabla f(x), x'-x \rangle 
    + \frac12 \sum_{i=1}^d l_i (x'_i - x_i)^2.
\]

\subsection{Эквивалентность с $\ell_\infty$–гладкостью}

Автор статьи показывает, что из separable smoothness следует $\ell_\infty$–гладкость с
\[
    L_\infty = \sum_{i=1}^d l_i.
\]

Для шагов вида $x_{t+1} = x_t + \alpha s$, где $s \in \{-1, +1\}^d$, обе формулировки дают одинаковую оценку:
\[
    f(x_t + \alpha s) \le
    f(x_t) + \alpha \langle \nabla f(x_t), s \rangle
    + \frac{\alpha^2}{2} \sum_{i=1}^d l_i.
\]

Таким образом, все результаты, полученные при separable smoothness, можно переписать через $\ell_\infty$–гладкость, что делает анализ более единым и естественным.

\section{Сходимость signGD и сравнение с GD}

\subsection{Оценка убывания функции (deterministic signGD)}

Если $f$ --- $L_\infty$–гладкая относительно $\|\cdot\|_\infty$, и мы используем нормированный steepest descent,
\[
    x_{t+1}
    = x_t - \frac{1}{L_\infty} \|\nabla f(x_t)\|_1 \, \text{sign}(\nabla f(x_t)),
\]
то выполняется оценка:
\[
    f(x_{t+1}) \le f(x_t) - \frac{1}{2L_\infty} \|\nabla f(x_t)\|_1^2.
\]

Отсюда следует
\[
    \frac{1}{T} \sum_{t=0}^{T-1} \|\nabla f(x_t)\|_1^2
    \le \frac{2L_\infty (f(x_0) - f^*)}{T}.
\]

\subsection{Сравнение с градиентным спуском}

Для классического GD:
\[
    x_{t+1} = x_t - \frac{1}{L_2}\nabla f(x_t)
\]
и
\[
    f(x_{t+1}) \le f(x_t) - \frac{1}{2L_2} \|\nabla f(x_t)\|_2^2.
\]

Сравнивая один шаг:
\begin{align*}
    I_{\text{GD}}(x_t) &= \frac{\|\nabla f(x_t)\|_2^2}{L_2},\\
    I_{\text{sign}}(x_t) &= \frac{\|\nabla f(x_t)\|_1^2}{L_\infty}.
\end{align*}

Вводится показатель плотности градиента:
\[
    \phi(z) = \frac{\|z\|_1^2}{d \|z\|_2^2} \in \left[\frac{1}{d}, 1\right].
\]

Тогда
\[
    \frac{I_{\text{sign}}(x_t)}{I_{\text{GD}}(x_t)}
    = \phi(\nabla f(x_t)) \cdot \frac{d L_2}{L_\infty}.
\]

SignGD может быть выгоднее, если:
\begin{itemize}
    \item градиенты \emph{плотные} по координатам ($\phi$ ближе к $1$);
    \item $L_\infty$ не слишком велик относительно $d L_2$ (геометрия задачи ``подходит'' под знаковый метод).
\end{itemize}

\section{Практическая реализация знакового метода}

Здесь собраны замечания, которые прямо полезны для реализации в коде.

\subsection{Базовый вариант алгоритма (signGD / signSGD)}

\begin{algorithm}[h]
\caption{signSGD (практическая версия)}
\begin{algorithmic}[1]
\Require начальная точка $x_0$, шаги $\{\eta_t\}$.
\For{$t = 0,1,2,\dots$}
    \State Вычислить стохастический градиент $g_t \approx \nabla f(x_t)$ по мини-батчу.
    \State $s_t \gets \text{sign}(g_t)$ \Comment{элементное применение знака}
    \State $x_{t+1} \gets x_t - \eta_t \, s_t$
\EndFor
\end{algorithmic}
\end{algorithm}

\paragraph{Комментарии к реализации:}
\begin{itemize}
    \item Вектор знаков $s_t$ можно хранить в \emph{1-битном формате} (например, \texttt{int8} или бинарные маски), что уменьшает трафик в распределённом случае.
    \item Если хочется добавить моментум, используется стандартная формула:
    \[
        m_{t+1} = \beta m_t + (1-\beta) s_t,\quad
        x_{t+1} = x_t - \eta_t m_{t+1}.
    \]
    \item Для стабильности шага обычно берут \emph{один скалярный learning rate} для всех координат.
\end{itemize}

\subsection{Рекомендации по выбору шага}

\begin{itemize}
    \item Теоретически для нормированного варианта: $\alpha = 1 / L_\infty$, где $L_\infty$ --- константа гладкости в $\ell_\infty$–норме. На практике её не знают.
    \item В реальном коде:
    \begin{itemize}
        \item использовать фиксированный шаг $\eta$ и подбирать его как в SGD;
        \item либо использовать стандартные схемы изменения шага по эпохам (step decay, cosine, и т.\,п.).
    \end{itemize}
\end{itemize}

\subsection{Стохастический режим и мини-батчи}

\begin{itemize}
    \item $g_t$ --- градиент по мини-батчу: $g_t = \frac{1}{B}\sum_{i \in \mathcal{B}_t} \nabla \ell(x_t; z_i)$.
    \item После вычисления градиента просто заменяем $g_t \mapsto \text{sign}(g_t)$.
    \item Важно: величина градиента по модулю не влияет напрямую на шаг — только его знак.
\end{itemize}

\subsection{Распределённый случай (коммуникационная эффективность)}

В распределённой настройке с $K$ воркерами:
\begin{itemize}
    \item на каждом воркере $k$ вычисляется свой стохастический градиент $g_t^{(k)}$;
    \item далее к серверу отправляется только $\text{sign}(g_t^{(k)})$;
    \item сервер агрегирует знаки (например, по majority vote) и обновляет параметры.
\end{itemize}

Это даёт коммуникацию порядка \emph{1 бита на координату} вместо 32/16 бит для float.

\subsection{Практический псевдокод псевдо-Python}

Ниже --- иллюстративный код, отражающий идею signSGD поверх обычного SGD.

\begin{verbatim}
# x - параметры модели (вектор или набор тензоров)
# lr - learning rate
# data_loader - источник мини-батчей

for epoch in range(num_epochs):
    for batch in data_loader:
        loss = f(x, batch)          # вычисляем функцию потерь
        g = grad(loss, x)           # градиент по x
        s = sign(g)                 # покоординатный знак
        x = x - lr * s              # шаг знакового метода
\end{verbatim}

\section{Выводы для реализации и анализа}

\begin{itemize}
    \item Знаковые методы (signGD/signSGD) легко реализуются: достаточно заменить $g_t$ на $\text{sign}(g_t)$ в стандартном SGD.
    \item Теоретически signGD --- это steepest descent в $\ell_\infty$–норме при $\ell_\infty$–гладкости.
    \item Сходимость определяется константой $L_\infty$ и нормой $\|\nabla f\|_1$.
    \item Сравнение с GD показывает, что знаковые методы особенно выгодны, когда:
    \begin{itemize}
        \item спектр Гессиана сильно анизотропен (есть большие собственные значения и много маленьких),
        \item Гессиан в некоторой степени ``диагонален'',
        \item градиенты плотные по координатам.
    \end{itemize}
    \item Adam можно интерпретировать как метод, где знак (sign) --- основная движущая сила, а адаптивные множители играют второстепенную роль.
\end{itemize}

\end{document}
