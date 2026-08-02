library(ggplot2)
library(dplyr)
library(readxl)

gen_df <- read_excel("antibody_benchmark_complete.xlsx", sheet="Generated PDBs")
ref_df <- read_excel("antibody_benchmark_complete.xlsx", sheet="Reference PDBs")


## Function to retrieve reference value from ref_df for a pdb_id and metric
## For use in stat_summary
get_ref__value <- function(pdb_id, metric) {
  ref_value <- ref_df %>%
    filter(pdb_id == pdb_id) %>%
    select(metric) %>%
    pull()
  return(ref_value)
}

## HADDOCK Score
p_had <- gen_df %>% 
  ggplot(aes(x=pdb_id, y=score, fill=pdb_id)) +
    geom_boxplot(alpha=0.7) +
    stat_summary(fun.y=get_ref__value, geom="point", shape=20, size=14, color="red", fill="red") +
    theme(legend.position="none") +
    scale_fill_brewer(palette="Set1")
