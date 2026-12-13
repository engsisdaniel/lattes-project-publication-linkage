-- All CVs (the sampling unit of the D4 split)
COPY (select lattes from curriculos_completos) TO STDOUT WITH CSV HEADER;
