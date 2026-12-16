#include "reg_test_common.h"
#include "_reg_ReadWriteImage.h"
#include <catch2/catch_approx.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#ifndef _WIN32
#include <sys/wait.h>
#endif

/**
 *  Input validation of the command-line tools on mixed 2D/3D inputs
 *
 *  The tools dimension their buffers from one input - the reference image, or the first
 *  transformation - and evaluate every other input into them, so a 2D input paired with a 3D
 *  one has to be refused before anything is allocated. That refusal lives in each tool's main
 *  function and is only observable from outside: the tools are run here as processes on tiny
 *  images in a temporary directory and must end with a failure status - not a signal - after
 *  naming the offending pair. A matched run per tool checks that valid inputs are accepted.
 *
 *  The last case checks intensity handling that is only visible at the tool level: reg_average
 *  averaging real values of scaled inputs, and reg_tools arithmetic on integer and mixed datatypes.
 *
 *  reg_resample is also run on the CUDA platform, when the build has it: the tool reads only the
 *  reference header, so the CUDA content must cope with a reference without data, and the GPU
 *  resampler is linear only, so other interpolations have to be refused rather than abort.
 */

using Catch::Matchers::ContainsSubstring;

namespace {

// Where CMake placed the tools
const std::filesystem::path kAppDir = NR_APP_DIR;

std::string App(const std::string& name) {
#ifdef _WIN32
    return (kAppDir / (name + ".exe")).string();
#else
    return (kAppDir / name).string();
#endif
}

// A temporary directory that goes away with the test case, named uniquely across concurrent
// test processes
struct ScratchDir {
    std::filesystem::path path;
    ScratchDir() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto salt = std::random_device{}();
        path = std::filesystem::temp_directory_path() /
               ("niftyreg_app_validation_" + std::to_string(stamp) + "_" + std::to_string(salt));
        std::filesystem::create_directories(path);
    }
    ~ScratchDir() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
    std::string File(const std::string& name) const { return (path / name).string(); }
};

struct RunResult {
    int exitCode = -1;
    bool crashed = false;   // ended by a signal rather than by returning from main
    std::string output;     // stdout and stderr
};

std::string Quote(const std::string& arg) { return "\"" + arg + "\""; }

// Run a tool with the given arguments, capturing its output in the scratch directory
RunResult Run(const ScratchDir& scratch, const std::string& app, const vector<std::string>& args) {
    const std::string logFile = scratch.File("output.log");
    std::string command = Quote(App(app));
    for (const auto& arg : args)
        command += " " + Quote(arg);
    command += " > " + Quote(logFile) + " 2>&1";
#ifdef _WIN32
    // cmd.exe strips the first and last quote of a command that starts with one; an outer pair
    // absorbs that
    command = "\"" + command + "\"";
#endif
    RunResult result;
    const int status = std::system(command.c_str());
#ifdef _WIN32
    result.exitCode = status;
#else
    if (status != -1 && WIFEXITED(status))
        result.exitCode = WEXITSTATUS(status);
    else
        result.crashed = true;
#endif
    std::ifstream log(logFile);
    std::stringstream buffer;
    buffer << log.rdbuf();
    result.output = buffer.str();
    return result;
}

// Smooth, strictly positive intensities so that every similarity measure has something to work on
NiftiImage MakeImage(const vector<NiftiImage::dim_t>& dims, const float offset) {
    NiftiImage image(dims, NIFTI_TYPE_FLOAT32);
    mat44 sform;
    Mat44Eye(&sform);
    for (int i = 0; i < 3; ++i) sform.m[i][3] = offset;
    image->sform_code = 1;
    image->sto_xyz = sform;
    image->sto_ijk = nifti_mat44_inverse(sform);
    image->qform_code = 0;
    auto data = image.data();
    size_t index = 0;
    for (int z = 0; z < image->nz; ++z)
        for (int y = 0; y < image->ny; ++y)
            for (int x = 0; x < image->nx; ++x, ++index)
                data[index] = 100.f + 40.f * cosf(0.31f * x + 0.4f) * cosf(0.23f * y + 1.1f) * cosf(0.27f * z + 0.7f)
                            + 25.f * cosf(0.11f * x - 0.07f * y + 0.19f * z + 2.f);
    return image;
}

NiftiImage MakeMask(const vector<NiftiImage::dim_t>& dims) {
    NiftiImage mask(dims, NIFTI_TYPE_UINT8);
    auto data = mask.data();
    for (size_t i = 0; i < mask.nVoxels(); ++i)
        data[i] = 1;
    return mask;
}

void Write(NiftiImage& image, const std::string& file) {
    reg_io_WriteImageFile(image, file.c_str());
}

void WriteIdentityAffine(const std::string& file) {
    std::ofstream affine(file);
    affine << "1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n";
}

// Every input the cases below need, in both dimensionalities, on disk
struct Inputs {
    ScratchDir scratch;
    std::string ref2d, ref3d, flo2d, flo3d, mask2d, mask3d, def2d, def3d, cpp2d, cpp3d, affine;
    Inputs() {
        NiftiImage image2d = MakeImage({ 16, 16 }, 0.f);
        NiftiImage image3d = MakeImage({ 12, 12, 12 }, 0.f);
        NiftiImage floating2d = MakeImage({ 16, 16 }, 1.f);
        NiftiImage floating3d = MakeImage({ 12, 12, 12 }, 1.f);
        NiftiImage maskImage2d = MakeMask({ 16, 16 });
        NiftiImage maskImage3d = MakeMask({ 12, 12, 12 });
        NiftiImage field2d = CreateDeformationField(image2d);
        NiftiImage field3d = CreateDeformationField(image3d);
        NiftiImage grid2d = CreateControlPointGrid(image2d, kProductionGridSpacing);
        NiftiImage grid3d = CreateControlPointGrid(image3d, kProductionGridSpacing);
        Write(image2d, ref2d = scratch.File("ref2d.nii"));
        Write(image3d, ref3d = scratch.File("ref3d.nii"));
        Write(floating2d, flo2d = scratch.File("flo2d.nii"));
        Write(floating3d, flo3d = scratch.File("flo3d.nii"));
        Write(maskImage2d, mask2d = scratch.File("mask2d.nii"));
        Write(maskImage3d, mask3d = scratch.File("mask3d.nii"));
        Write(field2d, def2d = scratch.File("def2d.nii"));
        Write(field3d, def3d = scratch.File("def3d.nii"));
        Write(grid2d, cpp2d = scratch.File("cpp2d.nii"));
        Write(grid3d, cpp3d = scratch.File("cpp3d.nii"));
        WriteIdentityAffine(affine = scratch.File("affine.txt"));
    }
    std::string Out(const std::string& name) const { return scratch.File(name); }
};

// A rejected pairing: the tool returns a failure status and names the disagreement
void RequireRejected(const RunResult& result, const std::string& diagnosis) {
    INFO(result.output);
    REQUIRE_FALSE(result.crashed);
    REQUIRE(result.exitCode == EXIT_FAILURE);
    REQUIRE_THAT(result.output, ContainsSubstring(diagnosis));
}

// A valid run: the tool returns success and produced its output file
void RequireCompleted(const RunResult& result, const std::string& outputFile) {
    INFO(result.output);
    REQUIRE_FALSE(result.crashed);
    REQUIRE(result.exitCode == EXIT_SUCCESS);
    REQUIRE(std::filesystem::exists(outputFile));
}

const std::string kMismatch = "must both be 2D or both be 3D";

} // namespace

TEST_CASE("reg_resample refuses mixed 2D/3D inputs", "[apps][validation]") {
    const Inputs in;
    const std::string out = in.Out("resampled.nii");

    SECTION("Reference and floating images") {
        RequireRejected(Run(in.scratch, "reg_resample", { "-ref", in.ref2d, "-flo", in.flo3d, "-res", out, "-voff" }), kMismatch);
        RequireRejected(Run(in.scratch, "reg_resample", { "-ref", in.ref3d, "-flo", in.flo2d, "-res", out, "-voff" }), kMismatch);
    }
    SECTION("Reference image and transformation") {
        RequireRejected(Run(in.scratch, "reg_resample", { "-ref", in.ref3d, "-flo", in.flo3d, "-trans", in.def2d, "-res", out, "-voff" }), kMismatch);
        RequireRejected(Run(in.scratch, "reg_resample", { "-ref", in.ref2d, "-flo", in.flo2d, "-trans", in.cpp3d, "-res", out, "-voff" }), kMismatch);
    }
    SECTION("Matched inputs") {
        RequireCompleted(Run(in.scratch, "reg_resample", { "-ref", in.ref3d, "-flo", in.flo3d, "-trans", in.cpp3d, "-res", out, "-voff" }), out);
        RequireCompleted(Run(in.scratch, "reg_resample", { "-ref", in.ref2d, "-flo", in.flo2d, "-trans", in.def2d, "-res", out, "-voff" }), out);
    }
}

TEST_CASE("reg_measure refuses mixed 2D/3D inputs", "[apps][validation]") {
    const Inputs in;
    const std::string out = in.Out("measure.txt");

    SECTION("Reference and floating images") {
        RequireRejected(Run(in.scratch, "reg_measure", { "-ref", in.ref3d, "-flo", in.flo2d, "-ncc" }), kMismatch);
        RequireRejected(Run(in.scratch, "reg_measure", { "-ref", in.ref2d, "-flo", in.flo3d, "-nmi" }), kMismatch);
    }
    SECTION("Reference image and mask") {
        RequireRejected(Run(in.scratch, "reg_measure", { "-ref", in.ref3d, "-flo", in.flo3d, "-rmask", in.mask2d, "-ncc" }),
                        "must be defined on the reference image grid");
    }
    SECTION("Matched inputs") {
        RequireCompleted(Run(in.scratch, "reg_measure", { "-ref", in.ref2d, "-flo", in.flo2d, "-rmask", in.mask2d, "-ncc", "-nmi", "-ssd", "-lncc", "-out", out }), out);
    }
}

TEST_CASE("reg_transform refuses mixed 2D/3D inputs", "[apps][validation]") {
    const Inputs in;
    const std::string out = in.Out("transform.nii");

    SECTION("Deformation field from a grid of the other dimensionality") {
        RequireRejected(Run(in.scratch, "reg_transform", { "-ref", in.ref2d, "-def", in.cpp3d, out }), kMismatch);
        RequireRejected(Run(in.scratch, "reg_transform", { "-ref", in.ref3d, "-disp", in.cpp2d, out }), kMismatch);
    }
    SECTION("Composition of fields of different dimensionality") {
        RequireRejected(Run(in.scratch, "reg_transform", { "-comp", in.def3d, in.def2d, out }), kMismatch);
        RequireRejected(Run(in.scratch, "reg_transform", { "-comp", in.def2d, in.def3d, out }), kMismatch);
        RequireRejected(Run(in.scratch, "reg_transform", { "-ref", in.ref3d, "-comp", in.cpp3d, in.def2d, out }), kMismatch);
        RequireRejected(Run(in.scratch, "reg_transform", { "-ref", in.ref2d, "-comp", in.affine, in.def3d, out }), kMismatch);
    }
    SECTION("Inversion onto a floating image of the other dimensionality") {
        RequireRejected(Run(in.scratch, "reg_transform", { "-invNrr", in.def3d, in.ref2d, out }), kMismatch);
        RequireRejected(Run(in.scratch, "reg_transform", { "-ref", in.ref2d, "-invNrr", in.cpp3d, in.ref3d, out }), kMismatch);
    }
    SECTION("Matched inputs") {
        RequireCompleted(Run(in.scratch, "reg_transform", { "-ref", in.ref3d, "-def", in.cpp3d, out }), out);
        RequireCompleted(Run(in.scratch, "reg_transform", { "-ref", in.ref2d, "-comp", in.cpp2d, in.def2d, out }), out);
        RequireCompleted(Run(in.scratch, "reg_transform", { "-comp", in.def3d, in.def3d, out }), out);
    }
}

TEST_CASE("reg_jacobian refuses mixed 2D/3D inputs", "[apps][validation]") {
    const Inputs in;
    const std::string out = in.Out("jacobian.nii");

    SECTION("Reference image and grid") {
        RequireRejected(Run(in.scratch, "reg_jacobian", { "-ref", in.ref2d, "-trans", in.cpp3d, "-jac", out }), kMismatch);
        RequireRejected(Run(in.scratch, "reg_jacobian", { "-ref", in.ref3d, "-trans", in.cpp2d, "-jacM", out }), kMismatch);
    }
    SECTION("Matched inputs") {
        RequireCompleted(Run(in.scratch, "reg_jacobian", { "-ref", in.ref3d, "-trans", in.cpp3d, "-jac", out }), out);
        RequireCompleted(Run(in.scratch, "reg_jacobian", { "-trans", in.def2d, "-jacM", out }), out);
    }
}

TEST_CASE("reg_tools refuses operands of another shape", "[apps][validation]") {
    const Inputs in;
    const std::string out = in.Out("tools.nii");

    SECTION("Voxel-wise arithmetic") {
        RequireRejected(Run(in.scratch, "reg_tools", { "-in", in.ref3d, "-add", in.flo2d, "-out", out }), "must have the same dimensions");
        RequireRejected(Run(in.scratch, "reg_tools", { "-in", in.ref2d, "-mul", in.flo3d, "-out", out }), "must have the same dimensions");
    }
    SECTION("NaN masking") {
        RequireRejected(Run(in.scratch, "reg_tools", { "-in", in.ref2d, "-nan", in.mask3d, "-out", out }), "must have the same dimensions");
    }
    SECTION("Matched inputs") {
        RequireCompleted(Run(in.scratch, "reg_tools", { "-in", in.ref3d, "-add", in.flo3d, "-out", out }), out);
        RequireCompleted(Run(in.scratch, "reg_tools", { "-in", in.ref2d, "-nan", in.mask2d, "-out", out }), out);
    }
}

TEST_CASE("reg_average refuses mixed 2D/3D inputs", "[apps][validation]") {
    const Inputs in;
    const std::string out = in.Out("average.nii");

    SECTION("Transformation of the other dimensionality") {
        RequireRejected(Run(in.scratch, "reg_average", { out, "-avg_tran", in.ref3d, in.def3d, in.flo3d, in.def2d, in.flo3d }), kMismatch);
        RequireRejected(Run(in.scratch, "reg_average", { out, "-avg_tran", in.ref2d, in.cpp2d, in.flo2d, in.cpp3d, in.flo2d }), kMismatch);
    }
    SECTION("Image of the other dimensionality") {
        RequireRejected(Run(in.scratch, "reg_average", { out, "-avg_tran", in.ref3d, in.affine, in.flo3d, in.affine, in.flo2d }), kMismatch);
        RequireRejected(Run(in.scratch, "reg_average", { out, "-avg", in.ref3d, in.flo2d }), kMismatch);
    }
    SECTION("Matched inputs") {
        RequireCompleted(Run(in.scratch, "reg_average", { out, "-avg_tran", in.ref3d, in.cpp3d, in.flo3d, in.def3d, in.flo3d }), out);
        RequireCompleted(Run(in.scratch, "reg_average", { out, "-avg", in.ref2d, in.flo2d }), out);
    }
}

TEST_CASE("reg_resample runs on the CUDA platform", "[apps][validation][cuda]") {
    if (!Platform::IsCudaEnabled())
        SKIP("CUDA is not enabled in this build");
    const Inputs in;

    SECTION("Linear interpolation") {
        const std::string out3d = in.Out("resampled3d.nii"), out2d = in.Out("resampled2d.nii");
        RequireCompleted(Run(in.scratch, "reg_resample", { "-ref", in.ref3d, "-flo", in.flo3d, "-trans", in.cpp3d, "-inter", "1", "-platf", "1", "-res", out3d, "-voff" }), out3d);
        RequireCompleted(Run(in.scratch, "reg_resample", { "-ref", in.ref2d, "-flo", in.flo2d, "-trans", in.def2d, "-inter", "1", "-platf", "1", "-res", out2d, "-voff" }), out2d);
    }
    SECTION("Other interpolations") {
        const std::string out = in.Out("resampled.nii");
        const std::string diagnosis = "only supports linear interpolation";
        RequireRejected(Run(in.scratch, "reg_resample", { "-ref", in.ref3d, "-flo", in.flo3d, "-platf", "1", "-res", out, "-voff" }), diagnosis);
        RequireRejected(Run(in.scratch, "reg_resample", { "-ref", in.ref3d, "-flo", in.flo3d, "-inter", "0", "-platf", "1", "-res", out, "-voff" }), diagnosis);
        REQUIRE_FALSE(std::filesystem::exists(out));
    }
}

namespace {

// A constant image of the given datatype, written with raw stored values and a scaling
// (NiftiImage::data() would apply the scaling to the values written through it)
template<class DataType>
std::string WriteConstant(const ScratchDir& scratch, const std::string& name, const int datatype,
                          const DataType stored, const float slope = 1, const float inter = 0) {
    NiftiImage image({ 8, 8, 8 }, datatype);
    image->sform_code = 1;
    Mat44Eye(&image->sto_xyz);
    image->sto_ijk = image->sto_xyz;
    image->scl_slope = slope;
    image->scl_inter = inter;
    DataType *data = static_cast<DataType*>(image->data);
    for (size_t i = 0; i < image.nVoxels(); ++i) data[i] = stored;
    const std::string file = scratch.File(name);
    reg_io_WriteImageFile(image, file.c_str());
    return file;
}

// The real value of the first voxel of an image file (NiftiImage::data() applies the scaling)
double FirstRealValue(const std::string& file) {
    const NiftiImage image = reg_io_ReadImageFile(file.c_str());
    return static_cast<double>(image.data()[0]);
}

} // namespace

TEST_CASE("reg_average and reg_tools work in real intensity units", "[apps][intensity]") {
    const ScratchDir scratch;
    const std::string out = scratch.File("out.nii");

    SECTION("reg_average applies each input's slope and intercept") {
        // stored 100 with slope 0.5 and intercept 3 is 53; averaged with 20 gives 36.5 (and not 60)
        const std::string scaled = WriteConstant<short>(scratch, "scaled.nii", NIFTI_TYPE_INT16, 100, 0.5f, 3.f);
        const std::string plain = WriteConstant<float>(scratch, "plain.nii", NIFTI_TYPE_FLOAT32, 20.f);
        RequireCompleted(Run(scratch, "reg_average", { out, "-avg", scaled, plain }), out);
        REQUIRE(FirstRealValue(out) == Catch::Approx(36.5));
    }
    SECTION("reg_tools computes mixed datatypes in floating point") {
        // NIfTI codes rank UINT16 (512) above FLOAT32 (16): 7 + 0.5 used to be stored as uint16 7
        const std::string integer = WriteConstant<unsigned short>(scratch, "u16.nii", NIFTI_TYPE_UINT16, 7);
        const std::string fraction = WriteConstant<float>(scratch, "half.nii", NIFTI_TYPE_FLOAT32, 0.5f);
        RequireCompleted(Run(scratch, "reg_tools", { "-in", integer, "-add", fraction, "-out", out }), out);
        REQUIRE(reg_io_ReadImageFile(out.c_str())->datatype == NIFTI_TYPE_FLOAT32);
        REQUIRE(FirstRealValue(out) == 7.5);
    }
    SECTION("reg_tools rounds integer results and says so") {
        const std::string integer = WriteConstant<short>(scratch, "i16.nii", NIFTI_TYPE_INT16, 2);
        const RunResult result = Run(scratch, "reg_tools", { "-in", integer, "-div", "3", "-out", out });
        RequireCompleted(result, out);
        REQUIRE(FirstRealValue(out) == 1);   // 2/3 rounded, not truncated to 0
        REQUIRE_THAT(result.output, ContainsSubstring("rounded to the nearest integer"));
    }
}

namespace {

// A stationary velocity of +1 mm along x on a 12^3 grid, stored either as a deformation velocity field
// (positions) or as a displacement velocity field (displacements)
std::string WriteVelocity(const ScratchDir& scratch, const std::string& name, const bool asDisplacement) {
    NiftiImage reference({ 12, 12, 12 }, NIFTI_TYPE_FLOAT32);
    setIdentitySform(reference);
    NiftiImage field = CreateDeformationField(reference);
    mat44 shift;
    Mat44Eye(&shift);
    shift.m[0][3] = 1.f;
    reg_affine_getDeformationField(&shift, field, false, nullptr);
    field->intent_p1 = DEF_VEL_FIELD;
    field->intent_p2 = 6;   // squaring steps
    if (asDisplacement) reg_getDisplacementFromDeformation(field);
    const std::string file = scratch.File(name);
    reg_io_WriteImageFile(field, file.c_str());
    return file;
}

// The x displacement at the centre voxel of a deformation or displacement field file
float CentreDisplacementX(const std::string& file, const bool isDeformation) {
    const NiftiImage field = reg_io_ReadImageFile(file.c_str());
    const size_t centre = (static_cast<size_t>(6) * field->ny + 6) * field->nx + 6;
    const float value = static_cast<const float*>(field->data)[centre];
    return isDeformation ? value - 6.f : value;
}

} // namespace

TEST_CASE("reg_transform treats a displacement velocity field like a deformation velocity field", "[apps][transform]") {
    // Every DISP_VEL_FIELD branch used to convert the wrong image (or in the wrong direction): -def/-disp,
    // -land and -comp aborted, and -flow silently wrote a wrong field
    const ScratchDir scratch;
    NiftiImage reference({ 12, 12, 12 }, NIFTI_TYPE_FLOAT32);
    setIdentitySform(reference);
    const std::string ref = scratch.File("ref.nii");
    reg_io_WriteImageFile(reference, ref.c_str());
    for (const bool asDisplacement : { false, true }) {
        SECTION(asDisplacement ? "DISP_VEL_FIELD" : "DEF_VEL_FIELD") {
            const std::string velocity = WriteVelocity(scratch, "velocity.nii", asDisplacement);
            const std::string out = scratch.File("out.nii");
            RequireCompleted(Run(scratch, "reg_transform", { "-ref", ref, "-disp", velocity, out }), out);
            REQUIRE(std::abs(CentreDisplacementX(out, false) - 1.f) < 1e-4f);
            RequireCompleted(Run(scratch, "reg_transform", { "-ref", ref, "-flow", velocity, out }), out);
            REQUIRE(std::abs(CentreDisplacementX(out, true) - 1.f) < 1e-4f);
            RequireCompleted(Run(scratch, "reg_transform", { "-ref", ref, "-comp", velocity, velocity, out }), out);
            REQUIRE(std::abs(CentreDisplacementX(out, true) - 2.f) < 1e-4f);
            const std::string landmarks = scratch.File("landmarks.txt"), warped = scratch.File("warped.txt");
            { std::ofstream file(landmarks); file << "5 5 5\n"; }
            RequireCompleted(Run(scratch, "reg_transform", { "-land", velocity, landmarks, warped }), warped);
            std::ifstream result(warped);
            float x = 0, y = 0, z = 0;
            result >> x >> y >> z;
            REQUIRE(std::abs(x - 6.f) < 1e-4f);
            REQUIRE(std::abs(y - 5.f) < 1e-4f);
            REQUIRE(std::abs(z - 5.f) < 1e-4f);
        }
    }
}

TEST_CASE("reg_f3d warns that -fmask needs -vel", "[apps][validation]") {
    // Without -vel the registration has no backward transformation, so a floating mask has nothing to act
    // on: the run goes ahead, and says the mask is ignored
    const Inputs in;
    const std::string cpp = in.Out("cpp.nii"), res = in.Out("res.nii");
    const vector<std::string> common = { "-ref", in.ref2d, "-flo", in.flo2d, "-ln", "1", "-maxit", "2",
                                         "-cpp", cpp, "-res", res };
    for (const bool velocity : { false, true }) {
        SECTION(velocity ? "with -vel" : "without -vel") {
            vector<std::string> args = common;
            args.insert(args.end(), { "-fmask", in.mask2d });
            if (velocity) args.push_back("-vel");
            const RunResult result = Run(in.scratch, "reg_f3d", args);
            INFO(result.output);
            RequireCompleted(result, cpp);
            REQUIRE((result.output.find("-fmask is only used with -vel") != std::string::npos) == !velocity);
        }
    }
}

TEST_CASE("reg_transform -comp applies an affine after a transformation that leaves the reference grid", "[apps][transform]") {
    // Trans3(x) = Trans2(Trans1(x)) wherever Trans1 sends x. An affine second transformation used to be sampled on
    // the reference grid and looked up at Trans1(x): outside that grid the look-up slides the edge value across,
    // which keeps the affine's translation and drops its rotation and scale. A first transformation that moves
    // the grid away, as one into a scanner's world does, was therefore composed wrongly
    const ScratchDir scratch;
    NiftiImage reference({ 12, 12, 12 }, NIFTI_TYPE_FLOAT32);
    setIdentitySform(reference);
    const std::string ref = scratch.File("ref.nii");
    reg_io_WriteImageFile(reference, ref.c_str());
    // Trans1 moves every voxel about 180 mm away; Trans2 turns by 90 degrees about z and shifts
    const std::string first = scratch.File("first.txt"), second = scratch.File("second.txt");
    { std::ofstream file(first); file << "1 0 0 150\n0 1 0 -90\n0 0 1 40\n0 0 0 1\n"; }
    { std::ofstream file(second); file << "0 -1 0 7\n1 0 0 -3\n0 0 1 5\n0 0 0 1\n"; }
    // Trans1 as a field: two affine files would be multiplied without going through a field at all
    const std::string field = scratch.File("field.nii"), out = scratch.File("out.nii");
    RequireCompleted(Run(scratch, "reg_transform", { "-ref", ref, "-def", first, field }), field);
    RequireCompleted(Run(scratch, "reg_transform", { "-ref", ref, "-comp", field, second, out }), out);

    const NiftiImage composed = reg_io_ReadImageFile(out.c_str());
    REQUIRE(composed->datatype == NIFTI_TYPE_FLOAT32);
    const size_t volume = composed.nVoxelsPerVolume();
    const float *position = static_cast<const float*>(composed->data);
    size_t index = 0;
    for (int k = 0; k < 12; ++k)
        for (int j = 0; j < 12; ++j)
            for (int i = 0; i < 12; ++i, ++index) {
                INFO("voxel (" << i << "," << j << "," << k << ")");
                // Trans1(x) = (i + 150, j - 90, k + 40), and Trans2(x, y, z) = (-y + 7, x - 3, z + 5)
                REQUIRE(std::abs(position[index] - (97.f - j)) < 1e-3f);
                REQUIRE(std::abs(position[volume + index] - (i + 147.f)) < 1e-3f);
                REQUIRE(std::abs(position[2 * volume + index] - (k + 45.f)) < 1e-3f);
            }
}

TEST_CASE("reg_transform -land applies an affine to landmarks outside the reference grid", "[apps][transform]") {
    // An affine is defined everywhere, so a landmark does not have to lie in the reference image. The landmarks
    // used to be looked up in a field sampled on the reference grid: outside that grid the look-up slides the edge
    // value across, which keeps the affine's translation and drops its rotation and scale
    const ScratchDir scratch;
    // A quarter turn about z and a shift: (x, y, z) -> (-y + 7, x - 3, z + 5)
    const std::string affine = scratch.File("affine.txt");
    { std::ofstream file(affine); file << "0 -1 0 7\n1 0 0 -3\n0 0 1 5\n0 0 0 1\n"; }
    const std::string ref = scratch.File("ref.nii"), landmarks = scratch.File("landmarks.txt");
    const std::string warped = scratch.File("warped.txt");

    SECTION("3D") {
        NiftiImage reference({ 12, 12, 12 }, NIFTI_TYPE_FLOAT32);
        setIdentitySform(reference);
        reg_io_WriteImageFile(reference, ref.c_str());
        // One landmark inside the 12 mm grid, two far outside it
        { std::ofstream file(landmarks); file << "5 4 3\n150 -90 40\n-200 310 -75\n"; }
        RequireCompleted(Run(scratch, "reg_transform", { "-ref", ref, "-land", affine, landmarks, warped }), warped);
        std::ifstream result(warped);
        const float expected[3][3] = { { 3.f, 2.f, 8.f }, { 97.f, 147.f, 45.f }, { -303.f, -203.f, -70.f } };
        for (const auto& want : expected) {
            float x = 0, y = 0, z = 0;
            result >> x >> y >> z;
            INFO("expected (" << want[0] << "," << want[1] << "," << want[2] << "), got (" << x << "," << y << "," << z << ")");
            REQUIRE(std::abs(x - want[0]) < 1e-3f);
            REQUIRE(std::abs(y - want[1]) < 1e-3f);
            REQUIRE(std::abs(z - want[2]) < 1e-3f);
        }
    }
    SECTION("2D") {
        NiftiImage reference({ 16, 16 }, NIFTI_TYPE_FLOAT32);
        setIdentitySform(reference);
        reg_io_WriteImageFile(reference, ref.c_str());
        { std::ofstream file(landmarks); file << "5 4\n150 -90\n"; }
        RequireCompleted(Run(scratch, "reg_transform", { "-ref", ref, "-land", affine, landmarks, warped }), warped);
        std::ifstream result(warped);
        const float expected[2][2] = { { 3.f, 2.f }, { 97.f, 147.f } };
        for (const auto& want : expected) {
            float x = 0, y = 0;
            result >> x >> y;
            INFO("expected (" << want[0] << "," << want[1] << "), got (" << x << "," << y << ")");
            REQUIRE(std::abs(x - want[0]) < 1e-3f);
            REQUIRE(std::abs(y - want[1]) < 1e-3f);
        }
    }
}
