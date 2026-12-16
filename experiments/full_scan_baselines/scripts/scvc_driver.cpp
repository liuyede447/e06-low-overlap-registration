// Driver for the released SCVC registration class (github.com/xingxuejun1989/SCVC, 18bed8dee4). Rules: plan.md.
//   scvc_driver normals <in> <out> <3dmatch|kitti>   denoising (3DMatch only) and normals, as in point_cloud_registration.cpp
//   scvc_driver pair <job> <out> <first repeat>      feature matching, full registration repeats, scoring of a given pose pool
// The reference pose never enters. Poses map the first cloud (model) to the second (scene), without inversion.
#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <random>
#include <algorithm>
#include <limits>
#include <omp.h>
#include "../3rdParty/eigen-3.4.0/Eigen/Dense"
#include "../3rdParty/kd_tree/FLANN/flann.hpp"
#define private public  // only to reach Pose_Verfication and the stored correspondences
#include "registration_SCVC.h"
#undef private
#include "registration_helpers.hpp"
using namespace scvc;
using namespace std;

template <class T> T get(istream& f) { T v; f.read((char*)&v, sizeof v); if (!f) { cerr << "short input\n"; exit(3); } return v; }
MatrixXf mat(istream& f, int r, int c) {
	Matrix<float, Dynamic, Dynamic, RowMajor> m(r, c);
	f.read((char*)m.data(), sizeof(float) * (size_t)r * c);
	if (!f) { cerr << "short matrix\n"; exit(3); }
	return m;
}
void put(ostream& f, const MatrixXf& a) { Matrix<float, Dynamic, Dynamic, RowMajor> m = a; f.write((char*)m.data(), sizeof(float) * m.size()); }
template <class T> void put(ostream& f, T v) { f.write((char*)&v, sizeof v); }

// samplepoint of point_cloud_registration.cpp, index part
VectorXi samplepoint(int row, int pointnum) {
	std::mt19937 gen(1);
	uniform_int_distribution<unsigned> u(0, row - 1);
	VectorXi index(row);
	for (int i = 0; i < row; i++) index(i) = i;
	for (int i = 0; i < pointnum; i++) { int r = u(gen); int a = index(i); index(i) = index(r); index(r) = a; }
	return index.head(pointnum);
}

void parameters(bool kitti, ppf_model_parameter& m, ppf_scenematching_parameter& s) {  // values of Registration_KITTI and Registration_3DMatch3DLoMatch
	m.relativeSamplingnum = 4000; m.PPF_anglenumber = 90; m.Sampling_threshold_Angles = 25; m.line_minlenght = 0.01;
	m.voting_top = 200; m.feature_num = 500; m.clutter_veri = kitti ? 10 : 25; m.overlap_angle = 130; m.overlap_dis = 2.5;
	m.overlap_vl_angle = kitti ? 3.0 : 2.0; m.overlap_n = kitti ? 0.3 : 2.0;
	s.relativeSamplingStep = 0; s.votepeakseffective = 2.0; s.voteAnglenum = 60; s.votepeaks_number = 1; s.samplingrate = 0.1;
	s.Clusteringdistance = kitti ? 3.0 : 1.0; s.ICP_nbIterations = 15; s.ICP_radius = kitti ? 5 : 12; s.ICP_neibor = 30;
}

int main(int argc, char** argv) {
	string what = argv[1];
	ifstream in(argv[2], ios::binary);
	if (what == "sample") {  // scvc_driver sample <n>: the author's draw of 5,000 rows
		VectorXi j = samplepoint(atoi(argv[2]), 5000);
		for (int i = 0; i < 5000; i++) cout << j(i) << "\n";
		return 0;
	}
	if (what == "normals") {
		bool kitti = string(argv[4]) == "kitti";
		int nk = get<int>(in), nd = get<int>(in);
		MatrixXf k = mat(in, nk, 3), d = mat(in, nd, 3);
		if (!kitti) d = StatisticsDenoise(d, 10, 0.9);
		MatrixXf all(k.rows() + d.rows(), 3);
		all << k, d;
		MatrixXf n = kitti ? normal(all, Vector3f(0, 0, 0), 25, 0.08) : normal(all, Vector3f(0, 0, 0), 30, 0.08);
		ofstream out(argv[3], ios::binary);
		put(out, (int)n.rows()); put(out, n);
		return out ? 0 : 4;
	}
	bool kitti = get<int>(in);
	int nm = get<int>(in), km = get<int>(in), ns = get<int>(in), ks = get<int>(in), dim = get<int>(in), repeats = get<int>(in), pool = get<int>(in);
	MatrixXf model = mat(in, nm, 6), scene = mat(in, ns, 6), fm = mat(in, km, dim), fs = mat(in, ks, dim);
	ppf_model_parameter mp; ppf_scenematching_parameter sp;
	parameters(kitti, mp, sp);
	SCVC_PSO_Match base(mp);
	base._R_model_para.scene.down_kdt = NULL;
	base.Modeldown(model, km);
	base.Scenedown(scene, ks);
	base.FeatureMatch_cos(fm, fs);
	int first = atoi(argv[4]);
	ofstream out(argv[3], ios::binary | (first ? ios::app : ios::trunc));
	if (!first) {
		for (int p = 0; p < pool; p++) {
			SPose3D_R r;
			for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) r.Pose(i, j) = get<double>(in);
			base.Pose_Verfication(r);
			put(out, r.overlap); put(out, r.occlude);
		}
		out.flush();
	}
	for (int k = first; k < repeats; k++) {
		SCVC_PSO_Match det(mp);
		det._R_model_para = base._R_model_para;
		det._R_model_para.scene.down_kdt = NULL;
		det.Correspondencepoint = base.Correspondencepoint;
		double t0 = omp_get_wtime();
		std::vector<SPose3D_R> res;
		det.match_SCVC_registration(res, sp);
		put(out, (double)k); put(out, omp_get_wtime() - t0);
		for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) put(out, (double)res[0].Pose(i, j));
		out.flush();
	}
	return 0;
}
