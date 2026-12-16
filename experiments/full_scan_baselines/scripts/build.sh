#!/bin/bash
# Builds the SCVC driver in WSL. The clone stays untouched; three lines are edited in a copy and the difference is written to scvc_gcc.patch.
set -e
S=${SCVC_ROOT:?set SCVC_ROOT to a clone of github.com/xingxuejun1989/SCVC at 18bed8d}
H="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
O=$HOME/build/scvc; rm -rf $O; mkdir -p $O; cp -r $S/src $S/3rdParty $O/; cd $O
sed -i 's/double feature_cos(RowVectorXf& a, RowVectorXf& b)/double feature_cos(const RowVectorXf\& a, const RowVectorXf\& b)/' src/algo/registration/registration_SCVC.h
sed -i 's/SCVC_PSO_Match::feature_cos(RowVectorXf& a, RowVectorXf& b)/SCVC_PSO_Match::feature_cos(const RowVectorXf\& a, const RowVectorXf\& b)/' src/algo/registration/registration_SCVC.cpp
# FLANN's any::cast() const returned a reference to a local variable; same one-line fix as later FLANN releases
python3 - <<'P'
p='3rdParty/kd_tree/FLANN/util/any.h';b=open(p,'rb').read();import re
n=re.sub(rb'void\* obj = const_cast<void\*>\(object\);(\s*)T\* r = reinterpret_cast<T\*>\(policy->get_value\(&obj\)\);', rb'T* r = reinterpret_cast<T*>(policy->get_value(const_cast<void**>(&object)));', b)
assert n!=b;open(p,'wb').write(n)
P
(diff -ru $S/src src; diff -ru $S/3rdParty/kd_tree 3rdParty/kd_tree) > $H/scvc_gcc.patch || true
F="-O3 -fopenmp -std=c++14 -w -fpermissive -I$H/stub -Isrc -Isrc/algo -Isrc/algo/registration"
for f in registration/registration_SCVC registration/registration_helpers $(cd src/algo; ls ICP_Princeton/{KDtree,ICP,TriMesh_*,remove,reorder_verts}.cpp | sed 's/.cpp//'); do g++ $F -c src/algo/$f.cpp -o $(basename $f).o & done; wait
g++ $F $H/scvc_driver.cpp *.o -o scvc_driver
ls -la scvc_driver; grep '^[-+]' $H/scvc_gcc.patch; g++ --version | head -1
