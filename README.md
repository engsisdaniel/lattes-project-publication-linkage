# Vínculo projeto–publicação na Plataforma Lattes

Reconstrução probabilística de qual artigo resultou de qual projeto de pesquisa no Lattes, usando as declarações
existentes como supervisão parcial (PU learning). Código do artigo do mestrado (PPGMCS/Unimontes).

O alvo não é o vínculo causal, que é inobservável, e sim o vínculo que um pesquisador diligente teria declarado.
A saída principal é a distribuição completa $\pi_{ij}$ por par artigo–projeto (D3), com 0 ou mais projetos por artigo (D1),
estimada fora da dobra com divisão por pesquisador inteiro (D4).

## Estrutura

```
vinculo/        biblioteca: configuração, acesso à base, features de equipe, modelo PU (COP), financiamento
pipeline/       pipeline principal, em ordem (p00 → p11)
robustez/       análises de robustez e comparações (independentes entre si, depois do pipeline)
sql/            consultas de extração da base bruta
split/          metadados do conjunto de teste travado (a lista de IDs é regenerada por p01 e não entra no git)
scripts/        execução em lote: principal, robustez, fumaça
```

Dados, resultados, modelos treinados, logs e `.env` ficam fora do git (`.gitignore`). Nada com ID Lattes é versionado.

## Instalação no servidor

Python 3.10 ou mais novo.

```bash
git clone <url-do-repositorio> vinculo && cd vinculo
python -m venv .venv && . .venv/bin/activate
# com GPU: instale primeiro o torch da sua versão de CUDA (https://pytorch.org/get-started/locally/), depois:
pip install -e ".[texto]"
cp config.example.env .env      # e edite
```

`pip install -e .` torna o pacote `vinculo` importável pelos scripts. Sem ele, rode com `PYTHONPATH=$PWD`.
O ambiente exato do piloto (Mac Intel, Python 3.12) está em `requirements-piloto.txt`.

### Configuração (`.env` ou variáveis de ambiente)

| variável | padrão | para quê |
|---|---|---|
| `DATA_DIR` | `./dados` | extrações e arquivos intermediários (grandes) |
| `RESULTADOS_DIR` | `./resultados` | tabelas CSV de saída |
| `SPLIT_DIR` | `./split` | lista do teste travado e metadados |
| `AMOSTRA` | `2000` | pesquisadores do desenvolvimento; `2000` reproduz o piloto, `0` usa todos |
| `NUCLEOS` | `8` | threads do DuckDB |
| `DISPOSITIVO` | `auto` | `cuda` se houver; ou `cpu`, `cuda:1`, `mps` |
| `LATTES_PSQL_MODO` | `docker` | `docker` (psql dentro do contêiner) ou `direto` (psql local com `PGHOST`, `PGPORT`, `PGUSER`, `PGPASSWORD`, `PGDATABASE`) |
| `LATTES_PG_CONTAINER`, `LATTES_PG_USER`, `LATTES_PG_DB` | `lattes-db-local`, `postgres`, `tarrafadb_lattes` | modo docker |
| `OPENALEX_API_KEY`, `CROSSREF_MAILTO` | vazio | opcionais, só para os scripts de robustez que consultam o OpenAlex/Crossref |

Toda consulta à base bruta abre a sessão com `default_transaction_read_only=on`. A base `ranking-dados-db` não é usada
aqui: a deduplicação dela está incompleta e só serviu a experimentos.

## Execução

Pipeline principal inteiro:

```bash
sh scripts/rodar_principal.sh                    # MiniLM congelado
sh scripts/rodar_principal.sh --com-codificador  # mais o codificador ajustado nos pares declarados (GPU)
```

Robustez (depois do principal, mesma `AMOSTRA`):

```bash
sh scripts/rodar_robustez.sh            # tudo; ou pu | fin | ranking
```

Teste de fumaça (60 pesquisadores, pastas próprias em `./fumaca`, não toca nos dados reais):

```bash
sh scripts/fumaca.sh 60
```

### Amostra × base completa

`AMOSTRA=2000` reproduz o piloto. `AMOSTRA=0` roda todos os pesquisadores elegíveis do desenvolvimento.
Os arquivos levam o rótulo da amostra (`..._am2000`, `..._todos`), então as duas versões convivem em `DATA_DIR`.
O teste travado (20% dos currículos, por hash com semente fixa) é o mesmo nos dois casos e nunca entra em ajuste;
`p01` confere o hash da lista contra `split/divisao_metadados.json` e avisa se mudou (o que acontece se a base crescer).

## Pipeline principal

| passo | o que faz | saídas principais |
|---|---|---|
| `p00_extrair` | extrai currículos, artigos, declarações e projetos da base bruta (só leitura) | `$DATA_DIR/*.csv.gz` |
| `p01_divisao` | sorteia o teste travado por currículo (D4) e mede vazamento por coautoria | `split/teste_pesquisadores.csv`, `split/*.json` |
| `p02_candidatos` | cópias de projeto, artigos, declarações, consultas e pares candidatos no desenvolvimento | `$DATA_DIR/piloto.duckdb` |
| `p03_amostra` | amostra **não** selecionada pela declaração, com estratos de pesquisador (SI-1) | `pares_pu_<A>.pkl`, `estratos_pu_<A>.pkl` |
| `p04_equipes` | equipes dos projetos e autores dos artigos, com nomes (D5) | `membros_pu_<A>.csv.gz`, `autores_pu_<A>.csv.gz` |
| `p05_treina_texto` | opcional: ajusta o MiniLM nos pares declarados (GPU recomendada) | `$DATA_DIR/minilm_sup/` |
| `p06_features` | features $x_{ij}$: equipe, janela, texto (cos e CSLS restrito ao autor, K=3) | `feat_pu_<tag><A>.pkl`, `vetores_pu_<tag><A>.npz` |
| `p07_irmas` | cópias irmãs do mesmo projeto, positivos sabidos, completude $k$ por captura e recaptura | `decl_irmas_pu_<A>.pkl`, `k_cr_pu_<A>.pkl`, `k_captura_pu_<A>.csv` |
| `p08_distribuicao` | modelo por cópia (COP), $\pi_{ij}$ completa fora da dobra, recalibração pelos placebos | `pi_pu_<tag><A>.pkl`, `distribuicao_pu_<tag><A>.csv` |
| `p09_limites_gamma` | limites por $\Gamma$ (identificação parcial) em torno do COP | `limites_gamma_pu_<tag><A>.csv` |
| `p10_teste_si1` | teste direto da SI-1 com os positivos sabidos | `teste_si1_pu_<tag><A>.csv` |
| `p11_faixas` | atribuição em três faixas (atribui, fracionado, fora) e sua precisão | `faixas/<tag><pi>/*.csv` |

`<A>` é o rótulo da amostra (`am2000`, `todos`); `<tag>` é vazio para o MiniLM congelado e `sup` para o ajustado.

## Robustez

| script | pergunta |
|---|---|
| `texto_ranking`, `texto_metricas`, `texto_agrupado`, `texto_pareado`, `texto_idioma` | ordenação dos candidatos por texto: TF-IDF × MiniLM, CSLS, idioma (amostra selecionada pela declaração, só ranking) |
| `texto_modelo` | modelo simples combinando features (logística) nessa amostra |
| `resumos_openalex`, `resumos_ganho`, `rodar_e5.sh` | ganho do resumo do OpenAlex e do codificador de texto longo (e5) |
| `propensao_si1` | $c_g$ por estrato sob SI-1, com validação semissintética |
| `sensibilidade_si2` | sensibilidade ao critério de completude (SI-2) e placebos |
| `estimadores_pu`, `arbitro_positivos` | Elkan–Noto × SAR-EM × COP, e o árbitro externo dos positivos sabidos |
| `propensao_x` | estimador sob SI-1′ ($e(x,g)$), com limites e validação |
| `precisao_codificador` | precisão da atribuição por versão do modelo (congelado × ajustado) |
| `fin1_extrai`, `fin2_openalex`, `fin3_mede` | evidência de financiamento FAPESP: cobertura, teto e ganho |
| `positivos_sabidos` | positivos sabidos unificados (irmãs + FAPESP) para calibrar a propensão e validar $\pi$ |
| `artigo_tem_projeto` | modelo no nível do artigo ("tem algum projeto?") |
| `ranking_estabilidade` | estabilidade do ranking de projetos da dissertação sob a incerteza do vínculo; `--projetos ARQ.csv` usa o mapeamento da deduplicação final |

## Mapa script → resultado do piloto

Os relatórios do piloto ficam fora deste repositório (pasta do artigo). Correspondência:

| relatório, seção | script | tabela |
|---|---|---|
| piloto §2 (teste travado, vazamento) | `p01_divisao` | `split/divisao_metadados.json`, `split/vazamento.json` |
| piloto §4.1–4.4 (ordenação, agrupada, idioma, estratos) | `texto_ranking`, `texto_metricas`, `texto_agrupado`, `texto_idioma`, `texto_pareado` | `consultas_*_*.csv`, `pareado_emb_tfidf_*.csv` |
| CSLS §2–3 | `texto_ranking --repr emb`, `texto_idioma` | idem |
| modelo §2 | `texto_modelo` | `modelo_*.csv` |
| modelo §5–6 (resumos, e5) | `resumos_openalex`, `resumos_ganho`, `rodar_e5.sh` | `ganho_*.csv` |
| propensão §4 ($c_g$) | `propensao_si1` | `propensao_pu_<A>*.csv` |
| propensão §6 (SI-2, placebos) | `sensibilidade_si2` | `sensibilidade_si2_*.csv` |
| propensão §7 ($\pi_{ij}$) | `p08_distribuicao` | `distribuicao_pu_<A>.csv` |
| propensão §8 (cópias irmãs, $k$) | `p07_irmas` | `k_captura_pu_<A>.csv`, `irmas_resumo_pu_<A>.csv` |
| propensão §9 (teste da SI-1) | `p10_teste_si1` | `teste_si1_pu_<A>.csv` |
| propensão §10 (codificador ajustado) | `p05_treina_texto`, `p06 --tag sup`, `precisao_codificador` | `distribuicao_pu_supam2000.csv`, `precisao_atribuicao.csv` |
| propensão §11 (EN × SAR × COP) | `estimadores_pu`, `arbitro_positivos` | `estimadores_pu_*.csv` |
| propensão §12 (SI-1′) | `propensao_x` | `si1linha_*.csv` |
| financiamento FAPESP | `fin1`–`fin3`, `positivos_sabidos`, `artigo_tem_projeto` | `financiamento/`, `positivos/`, `artigo/` |
| teste de estabilidade do ranking | `ranking_estabilidade` | `ranking/` |
| três faixas | `p11_faixas` | `faixas/` |

## Reprodutibilidade conferida

Com os dados do piloto (`AMOSTRA=2000`):

- `p01` reproduz a lista do teste travado (sha256 `b2f3af77…f209e2`, 130.457 currículos de teste).
- `p02` reproduz as contagens de todas as tabelas (`cop`, `consultas`, `pares`, `decl`, …).
- `p07` reproduz os 330 positivos sabidos do piloto, par a par, e $k$ do dono 0,46 [0,33; 0,59].
- `fin3_mede`, `positivos_sabidos` e `artigo_tem_projeto` reproduzem as tabelas do piloto exatamente.
- `p08`: $\pi$ sem recalibração idêntica; com recalibração difere em até 0,002, porque o sorteio do placebo temporal
  do piloto dependia da ordem de linhas devolvida pelo DuckDB em paralelo. A ordem agora é fixa (determinístico).

## Diferenças em relação ao piloto e pendências

- `p07_irmas` é novo: no piloto as cópias irmãs e a captura e recaptura foram feitas fora de script.
- `p09_limites_gamma` é novo e ainda não rodou no piloto.
- O placebo "fora do autor" usa, acima de 200 mil projetos, um índice por ano com rejeição dos projetos do próprio autor:
  mesma distribuição, outros sorteios. Na amostra de 2.000 o laço é o do piloto.
- Codificador ajustado (`p05`) com `AMOSTRA=0`: o treino usa pares declarados de pesquisadores que também estão na
  amostra PU; para a base completa falta o ajuste cruzado por dobra (um codificador por dobra de D4). Até lá, use o
  MiniLM congelado como resultado principal na base completa.
- Coluna de $\pi$ padrão em `p11`, `fin3`, `positivos_sabidos`, `artigo_tem_projeto` e `ranking_estabilidade`:
  `pi_k0.8_cal` (como no piloto). Com `k_cr` disponível, a alternativa do protocolo é `pi_kcr_cal`.
- `ranking_estabilidade --projetos` espera o mapeamento cópia → projeto da deduplicação final (D5), ainda pendente.
