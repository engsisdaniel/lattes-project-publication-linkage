"""p02: consultas (artigos com projeto declarado) e projetos candidatos, só no conjunto de desenvolvimento.

Unidade da consulta: artigo i do currículo k com ao menos um projeto de pesquisa declarado na cópia de k.
Candidatos: projetos de pesquisa do mesmo currículo k com t_pub em [t_ini - D1, t_fim + D2],
t_fim = 2026 quando ausente (indicador fim_imputado).
Deduplicação dentro do currículo (D5, versão mínima): cópias com o mesmo nome normalizado e o mesmo
ano de início são o mesmo projeto; artigos com o mesmo título normalizado e ano são o mesmo artigo.

Saídas: tabelas cop, dev_proj, dev_art, art_seq, decl, consultas, pares em $DATA_DIR/piloto.duckdb
Uso: python pipeline/p02_candidatos.py   (depois de p01_divisao.py)
"""
from vinculo import config as cfg
import os, duckdb

D = cfg.D
D1, D2, FIM_AUSENTE = cfg.D1, cfg.D2, cfg.FIM_AUSENTE
con = duckdb.connect(f"{D}/piloto.duckdb")
con.execute(f"pragma threads={cfg.NUCLEOS}")
cfg.teste_ids()   # falha cedo se o teste travado não existe
con.execute(f"create or replace table teste as select lattes from read_csv('{cfg.arq_teste()}', header=true, types={{'lattes':'VARCHAR'}})")

NORM = "trim(regexp_replace(lower(strip_accents({c})), '[^a-z0-9]+', ' ', 'g'))"

# Projetos de desenvolvimento, deduplicados dentro do currículo
con.execute(f"""
create or replace table cop as
select lattes, pkey, try_cast(ano_ini as int) ini, try_cast(nullif(ano_fim,'') as int) fim,
       nome, descricao, coalesce(dono_resp,false) dono_resp,
       lattes || '|' || {NORM.format(c='nome')} || '|' || coalesce(ano_ini,'') pid
from read_csv('{D}/projetos.csv.gz', header=true, sample_size=-1,
     types={{'lattes':'VARCHAR','pkey':'VARCHAR','ano_ini':'VARCHAR','ano_fim':'VARCHAR','membros_id':'VARCHAR'}})
where lattes not in (select lattes from teste)
""")
con.execute(f"""
create or replace table dev_proj as
select pid, any_value(lattes) lattes, any_value(ini) ini, max(fim) fim, max(fim) is null fim_imputado,
       coalesce(max(fim), {FIM_AUSENTE}) fim_imp, arg_max(nome, length(nome)) nome,
       arg_max(descricao, length(descricao)) descricao, max(length(descricao)) len_desc,
       bool_or(dono_resp) dono_resp, count(*) n_copias
from cop where ini between 1950 and 2026 group by pid
""")

# Artigos de desenvolvimento, deduplicados dentro do currículo
con.execute(f"""
create or replace table art0 as
select id, lattes, sequencia, ano, titulo, coalesce(nullif(titulo_normalizado,''), {NORM.format(c='titulo')}) tnorm, idioma
from read_csv('{D}/artigos.csv.gz', header=true, sample_size=-1,
     types={{'lattes':'VARCHAR','coaut_id':'VARCHAR','titulo':'VARCHAR','titulo_normalizado':'VARCHAR'}})
where lattes not in (select lattes from teste) and ano between 1950 and 2026 and length(titulo) > 0
""")
con.execute("""
create or replace table dev_art as
select lattes || '|' || tnorm || '|' || ano aid, any_value(lattes) lattes, any_value(ano) ano,
       arg_max(titulo, length(titulo)) titulo, any_value(tnorm) tnorm, mode(idioma) idioma, list(sequencia) seqs
from art0 group by 1
""")
con.execute("create or replace table art_seq as select aid, lattes, unnest(seqs) sequencia from dev_art")

# Declarações ligadas: (projeto dedup, artigo dedup)
con.execute(f"""
create or replace table decl as
select distinct c.pid, s.aid
from read_csv('{D}/declaracoes.csv.gz', header=true, types={{'lattes':'VARCHAR','pkey':'VARCHAR','seq_prod':'VARCHAR'}}) d
join cop c on c.lattes=d.lattes and c.pkey=d.pkey
join art_seq s on s.lattes=d.lattes and s.sequencia=try_cast(d.seq_prod as int)
join dev_proj p on p.pid=c.pid
""")

# Consultas e pares candidatos
con.execute(f"""
create or replace table consultas as
select a.aid, a.lattes, a.ano, a.idioma, count(*) n_decl from decl d join dev_art a using(aid) group by all
""")
con.execute(f"""
create or replace table pares as
select q.aid, q.lattes, p.pid, (d.pid is not null) declarado
from consultas q join dev_proj p on p.lattes=q.lattes and q.ano between p.ini - {D1} and p.fim_imp + {D2}
left join decl d on d.aid=q.aid and d.pid=p.pid
""")
# Teto do bloqueio: fração de declarações que sobrevivem ao bloqueio
print(con.execute("""
select count(*) n_decl, avg((pr.aid is not null)::int) frac_no_bloqueio
from decl d left join pares pr on pr.aid=d.aid and pr.pid=d.pid
""").fetchdf())
print(con.execute("""
select count(*) n_consultas, avg(n_cand) media_cand, median(n_cand) mediana_cand,
       avg((n_cand=1)::int) frac_1cand, avg((n_rel=0)::int) frac_sem_decl_no_bloqueio, count(distinct lattes) n_pesq
from (select aid, any_value(lattes) lattes, count(*) n_cand, sum(declarado::int) n_rel from pares group by aid)
""").fetchdf())
for t in ["dev_proj", "dev_art", "consultas", "pares", "decl"]:
    print(t, con.execute(f"select count(*) from {t}").fetchone())
