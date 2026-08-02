library(ggplot2)
library(gridExtra)
library(dplyr)
library(readxl)

ref_df <- read_excel("antibody_benchmark_complete.xlsx", sheet="Reference PDBs") %>% 
  select(pdb_id, category, score, vdw, elec, desolv, bsa, total)

gen_df <- read_excel("antibody_benchmark_complete.xlsx", sheet="Generated PDBs") %>% 
  select(pdb_id, generated_id, score, vdw, elec, desolv, bsa, total) %>% 
  left_join(select(ref_df, pdb_id, category), by = "pdb_id") %>% 
  mutate(pdb_id = factor(pdb_id, levels=ref_df$pdb_id))


## HADDOCK Score
p_had <- gen_df %>% 
  ggplot(aes(x=pdb_id, y=score, fill=category)) +
  geom_boxplot(alpha=0.7) +
  geom_point(
    data = ref_df,
    aes(x = pdb_id, y = score),
    shape="—",
    color = "blue",
    size = 6,
    inherit.aes = FALSE
  ) +
  ylim(-575, 100) + 
  theme_linedraw() + 
  theme(legend.position = "none") +
  labs(y = "HADDOCK Score", x = "PDB ID")

## Van der Waals Energy
p_vdw <- gen_df %>% 
  ggplot(aes(x=pdb_id, y=vdw, fill=category)) +
  geom_boxplot(alpha=0.7) +
  geom_point(
    data = ref_df,
    aes(x = pdb_id, y = vdw),
    shape="—",
    color = "blue",
    size = 6,
    inherit.aes = FALSE
  ) +
  ylim(-350, 100) + 
  theme_linedraw() + 
  theme(legend.position = "none") +
  labs(y = "Van der Waals Energy", x = "PDB ID")

## Electrostatic Energy
p_ele <- gen_df %>% 
  ggplot(aes(x=pdb_id, y=elec, fill=category)) +
  geom_boxplot(alpha=0.7) +
  geom_point(
    data = ref_df,
    aes(x = pdb_id, y = elec),
    shape="—",
    color = "blue",
    size = 6,
    inherit.aes = FALSE
  ) +
  ylim(-1300, 100) + 
  theme_linedraw() + 
  theme(legend.position = "none") +
  labs(y = "Electrostatic Score", x = "PDB ID")

## Desolvation Energy
p_des <- gen_df %>% 
  ggplot(aes(x=pdb_id, y=desolv, fill=category)) +
  geom_boxplot(alpha=0.7) +
  geom_point(
    data = ref_df,
    aes(x = pdb_id, y = desolv),
    shape="—",
    color = "blue",
    size = 6,
    inherit.aes = FALSE
  ) +
  ylim(-100, 15) + 
  theme_linedraw() + 
  theme(legend.position = "none") +
  labs(y = "Desolvation Energy", x = "PDB ID")


## Buried Surface Area
p_bsa <- gen_df %>% 
  ggplot(aes(x=pdb_id, y=bsa, fill=category)) +
  geom_boxplot(alpha=0.7) +
  geom_point(
    data = ref_df,
    aes(x = pdb_id, y = bsa),
    shape="—",
    color = "blue",
    size = 6,
    inherit.aes = FALSE
  ) +
  ylim(900, 7900) + 
  scale_y_log10() +
  theme_linedraw() + 
  theme(legend.position = "none") +
  labs(y = "Buried Surface Area", x = "PDB ID")


## Total Score
p_tot <- gen_df %>% 
  ggplot(aes(x=pdb_id, y=total, fill=category)) +
  geom_boxplot(alpha=0.7) +
  geom_point(
    data = ref_df,
    aes(x = pdb_id, y = total),
    shape="—",
    color = "blue",
    size = 6,
    inherit.aes = FALSE
  ) +
  ylim(-1400, 100) + 
  theme_linedraw() + 
  theme(legend.position = "none") +
  labs(y = "Total Energy", x = "PDB ID")


grid.arrange(
  p_had, p_tot,
  p_vdw, p_ele,
  p_des, p_bsa,
  nrow=6, ncol=1)




## Summary Table
comparison_df <- gen_df %>% 
  left_join(ref_df, by="pdb_id",suffix=c("","_ref")) %>% 
  mutate(
    score_better_than_ref = score < score_ref,
    vdw_better_than_ref = vdw < vdw_ref,
    elec_better_than_ref = elec < elec_ref,
    desolv_better_than_ref = desolv < desolv_ref,
    bsa_better_than_ref = bsa > bsa_ref,
    total_better_than_ref = total < total_ref 
  )


overall_summary_df <- comparison_df %>%
  summarise(
      score_min = min(score),
      score_mean = mean(score),
      score_sd = sd(score),
      score_pct_better_than_ref = mean(score_better_than_ref),
      
      vdw_min = min(vdw),
      vdw_mean = mean(vdw),
      vdw_sd = sd(vdw),
      vdw_pct_better_than_ref = mean(vdw_better_than_ref),
      
      elec_min = min(elec),
      elec_mean = mean(elec),
      elec_sd = sd(elec),
      elec_pct_better_than_ref = mean(elec_better_than_ref),
      
      
      desolv_min = min(desolv),
      desolv_mean = mean(desolv),
      desolv_sd = sd(desolv),
      desolv_pct_better_than_ref = mean(desolv_better_than_ref),
      
      
      bsa_max = max(bsa),
      bsa_mean = mean(bsa),
      bsa_sd = sd(bsa),
      bsa_pct_better_than_ref = mean(bsa_better_than_ref),
      
      total_min = min(total),
      total_mean = mean(total),
      total_sd = sd(total),
      total_pct_better_than_ref = mean(total_better_than_ref)
  ) %>% t()

## Make a summary table of the reference and generated scores for each PDB ID
summary_df <- comparison_df %>%
  group_by(pdb_id) %>%
  summarise(
    score_min = min(score),
    score_mean = mean(score),
    score_sd = sd(score),
    score_pct_better_than_ref = mean(score_better_than_ref),
    
    vdw_min = min(vdw),
    vdw_mean = mean(vdw),
    vdw_sd = sd(vdw),
    vdw_pct_better_than_ref = mean(vdw_better_than_ref),
    
    elec_min = min(elec),
    elec_mean = mean(elec),
    elec_sd = sd(elec),
    elec_pct_better_than_ref = mean(elec_better_than_ref),
    
    
    desolv_min = min(desolv),
    desolv_mean = mean(desolv),
    desolv_sd = sd(desolv),
    desolv_pct_better_than_ref = mean(desolv_better_than_ref),
    
    
    bsa_max = max(bsa),
    bsa_mean = mean(bsa),
    bsa_sd = sd(bsa),
    bsa_pct_better_than_ref = mean(bsa_better_than_ref),
    
    total_min = min(total),
    total_mean = mean(total),
    total_sd = sd(total),
    total_pct_better_than_ref = mean(total_better_than_ref)
  )


readr::write_csv(summary_df, "benchmark_summary.csv")
