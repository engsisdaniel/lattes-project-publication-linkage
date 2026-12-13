-- All CVs (the sampling unit of the D4 split)
COPY (select lattes from __CVS__) TO STDOUT WITH CSV HEADER;
