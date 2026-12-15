cd $RESEARCH_ROOT/experiments/registration_evaluation
export PYTHONDONTWRITEBYTECODE=1
exec python $RESEARCH_ROOT/experiments/geotransformer/scripts/"$@"
