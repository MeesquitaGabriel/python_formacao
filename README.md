# Detecção de Fraudes em Cartões de Crédito

Projeto de Machine Learning para identificar transações fraudulentas em
cartões de crédito usando Python, scikit-learn, XGBoost e SHAP.

## Problema e desbalanceamento

A base contém 284.807 transações, sendo 492 fraudes (aproximadamente
0,1727%). A acurácia isolada pode enganar: um classificador que prevê
todas as transações como normais alcançaria cerca de 99,83% de acurácia,
mas não detectaria nenhuma fraude.

A avaliação prioriza a classe positiva (`Class = 1`): - **Recall:**
fraudes reais identificadas. - **Precisão:** proporção dos alertas que
realmente são fraudes. - **F1-score:** equilíbrio entre precisão e
recall. - **PR-AUC:** desempenho resumido na curva precisão-recall.

## Dados e preparação

O notebook lê a base diretamente da URL, sem armazenar o CSV no
repositório:

https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv

A preparação inclui: 1. aplicação de `np.log1p` na variável `Amount`; 2.
separação das variáveis explicativas e do alvo `Class`; 3. divisão
treino/teste estratificada com `stratify=y`; 4. padronização com
`StandardScaler` dentro de `Pipeline`, evitando vazamento de dados.

As variáveis `V1` a `V28` já são componentes PCA anonimizados.

## Modelos e avaliação

O notebook compara: - Regressão Logística com
`class_weight='balanced'`; - Random Forest com
`class_weight='balanced'`; - XGBoost com `scale_pos_weight`.

São apresentados relatórios de classificação, matrizes de confusão,
curvas ROC e Precisão-Recall e uma tabela com recall, precisão, F1,
ROC-AUC, PR-AUC e acurácia. A interpretação dos resultados deve
priorizar as métricas da classe fraude, não a acurácia geral.

## Limiar e explicabilidade

Além do limiar padrão de 0,5, o notebook testa 0,3 para a Regressão
Logística. Diminuir o limiar tende a aumentar o recall, mas pode elevar
os falsos positivos; a escolha deve considerar o custo de investigação
dos alertas.

A importância das variáveis do Random Forest oferece uma visão global. O
SHAP é aplicado ao XGBoost para mostrar contribuições globais e uma
explicação local. Como `V1` a `V28` são componentes PCA, não possuem
interpretação direta como atributos originais do cartão.

## O que foi implementado

-   leitura do dataset pela URL;
-   análise explícita do desbalanceamento;
-   transformação logarítmica de `Amount`;
-   divisão estratificada e padronização sem vazamento;
-   comparação de três algoritmos;
-   avaliação com métricas adequadas à classe fraude;
-   comparação de limiares;
-   `GridSearchCV` com seleção por recall;
-   explicabilidade global e local com SHAP.

## Como executar

Abra `deteccao_fraudes_cartao.ipynb` no Google Colab e execute as
células em ordem. O CSV é carregado diretamente da URL.

Dependências (se necessário):

``` bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap jupyter
```

## Estrutura sugerida

``` text
.
├── deteccao_fraudes_cartao.ipynb
└── README.md
```

## Melhorias futuras

-   comparar undersampling e oversampling dentro dos folds de treino;
-   adicionar validação temporal;
-   avaliar calibração de probabilidades e custos de falsos
    positivos/falsos negativos;
-   criar atributos comportamentais e monitorar drift;
-   ampliar a busca de hiperparâmetros e testar outros classificadores.

> Os resultados são experimentais e não devem ser usados isoladamente
> para decisões financeiras reais.
