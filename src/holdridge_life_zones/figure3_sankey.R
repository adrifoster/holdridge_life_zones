library(dplyr)
library(ggsankey)
library(ggplot2)

args = commandArgs(trailingOnly = TRUE)

data_dir = args[1]
in_file = args[2]
out_dir  = args[3]
out_file = args[4]

get_dat_long = function(file_name, zones, target_column){
  
  dat = read.csv(file_name) %>%
    dplyr::select(source_label, target_label, all_of(target_column), period)
  colnames(dat) = c('source', 'target', 'value', 'type')
  
  dat_long <- ggsankey::make_long(dat, source, target, value = "value")
  dat_long = dplyr::mutate(dat_long,
      node = factor(node, levels = zones),
      next_node = factor(next_node, levels = zones))
  
  return(dat_long)
  
  }

zonal_sankey = function(dat_long, ystart, yend, color_map, use_labels=FALSE){
  
  p = ggplot(dat_long, aes(x = x,
                           next_x = next_x,
                           node = node,
                           next_node = next_node,
                           fill = factor(node),
                           label=node,
                           value=value)) +
    geom_sankey(color='white', linewidth=0.1) +
    theme_sankey(base_size=16) +
    xlab(NULL) +
    scale_x_discrete(labels = c(ystart, yend)) +
    theme(axis.text.x = element_text(size=16)) +
    ylab(NULL)
  
  if (use_labels){
    
    p = p + geom_sankey_label(data=dplyr::filter(dat_long, x == 'source'),
                              size = 3.5, color = 1, hjust=1.2, fill='white') +
      geom_sankey_label(data=dplyr::filter(dat_long, x == 'target'),
                        size = 3.5, color = 1, hjust=-0.1, fill='white')
    
  }
  p = p + scale_fill_manual(values=color_map, name='Life Zone', guide='none') 
  return(p)
}

plot_sankey = function(file_name, zones, color_map, use_labels=FALSE,
                       target_column='mean_area', ystart=2000, yend=2095){
  
  dat_long = get_dat_long(file_name, zones, target_column)
  p = zonal_sankey(dat_long, ystart, yend, color_map, use_labels)
  
  return(p)
  
}

data_file_name = file.path(data_dir, in_file)
holdridge_zone_file = file.path(data_dir, 'holdridge_zones.csv')

holdridge_zones = read.csv(holdridge_zone_file) %>%
  dplyr::arrange(holdridge_zone_index, aggregated_zone_index) %>%
  mutate(holdridge_zone = forcats::fct_reorder(holdridge_zone, holdridge_zone_index),
         aggregated_zone = forcats::fct_reorder(aggregated_zone, aggregated_zone_index))

color_map = setNames(holdridge_zones$aggregated_color,
                      holdridge_zones$aggregated_zone)
color_map = color_map[!duplicated(names(color_map))]

zones = unique(holdridge_zones$aggregated_zone)

png(file.path(out_dir, out_file), height=8, width=7, res=300, units='in')
print(plot_sankey(data_file_name, zones, color_map))
dev.off()

