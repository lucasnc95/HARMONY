// Minimal writer of legacy VTK files (STRUCTURED_POINTS, binary) for a
// regular nx x ny x nz grid. ParaView and VisIt open them directly, and a
// numbered series (name_0000.vtk, name_0001.vtk, ...) is loaded as a time
// series.
//
//   vtk::StructuredPoints out("tissue_0003.vtk", "t = 3 ms", nx, ny, nz, dx);
//   out.add("Vm", vm);            // one value per point, x fastest, then y, then z
//   out.add("device", owner);     // int values
//   out.close();
//
// With stride s > 1 only every s-th point along each axis is written (the
// fields are still given for the whole grid), so the file is about s^3 times
// smaller; the spacing is scaled accordingly.
//
// The legacy binary format is big-endian; values are converted when written.

#ifndef HARMONY_EXAMPLES_VTK_WRITER_HPP
#define HARMONY_EXAMPLES_VTK_WRITER_HPP

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace vtk {

class StructuredPoints {
public:
    StructuredPoints(const std::string& path, const std::string& title, int nx, int ny, int nz, double spacing,
                     int stride = 1)
        : out_(path, std::ios::binary), nx_(nx), ny_(ny), nz_(nz), stride_(stride < 1 ? 1 : stride),
          points_(static_cast<std::size_t>(nx) * ny * nz) {
        if (!out_) throw std::runtime_error("cannot write " + path);
        for (int i = 0; i < nx_; i += stride_) xs_.push_back(i);
        for (int i = 0; i < ny_; i += stride_) ys_.push_back(i);
        for (int i = 0; i < nz_; i += stride_) zs_.push_back(i);
        const double h = spacing * stride_;
        out_ << "# vtk DataFile Version 3.0\n"
             << title.substr(0, 255) << "\n"
             << "BINARY\n"
             << "DATASET STRUCTURED_POINTS\n"
             << "DIMENSIONS " << xs_.size() << " " << ys_.size() << " " << zs_.size() << "\n"
             << "ORIGIN 0 0 0\n"
             << "SPACING " << h << " " << h << " " << h << "\n"
             << "POINT_DATA " << xs_.size() * ys_.size() * zs_.size() << "\n";
    }

    // Scalar field written as float32 (any arithmetic input type).
    template <typename T>
    void add(const std::string& name, const std::vector<T>& values) {
        check(values.size());
        out_ << "SCALARS " << name << " float 1\nLOOKUP_TABLE default\n";
        write_sampled(values, [](const T& v) { return static_cast<float>(v); });
    }

    // Scalar field written as int32 (e.g. the device that owns each point).
    void add(const std::string& name, const std::vector<int>& values) {
        check(values.size());
        out_ << "SCALARS " << name << " int 1\nLOOKUP_TABLE default\n";
        write_sampled(values, [](int v) { return v; });
    }

    void close() { out_.close(); }

private:
    // Writes the sampled points (x fastest, then y, then z), big-endian.
    template <typename T, typename Convert>
    void write_sampled(const std::vector<T>& values, Convert convert) {
        std::vector<char> buf(xs_.size() * ys_.size() * zs_.size() * 4);
        std::size_t k = 0;
        for (int z : zs_) {
            for (int y : ys_) {
                const std::size_t row = (static_cast<std::size_t>(z) * ny_ + static_cast<std::size_t>(y)) * nx_;
                for (int x : xs_) put_big_endian(&buf[4 * k++], convert(values[row + static_cast<std::size_t>(x)]));
            }
        }
        out_.write(buf.data(), static_cast<std::streamsize>(buf.size()));
        out_ << "\n";
    }

    void check(std::size_t n) const {
        if (n != points_) throw std::runtime_error("vtk: field size does not match the grid");
    }

    template <typename V>
    static void put_big_endian(char* dst, V value) {
        static_assert(sizeof(V) == 4, "4-byte values only");
        std::uint32_t bits = 0;
        std::memcpy(&bits, &value, 4);
        dst[0] = static_cast<char>((bits >> 24) & 0xFF);
        dst[1] = static_cast<char>((bits >> 16) & 0xFF);
        dst[2] = static_cast<char>((bits >> 8) & 0xFF);
        dst[3] = static_cast<char>(bits & 0xFF);
    }

    std::ofstream out_;
    int nx_, ny_, nz_, stride_;
    std::size_t points_;
    std::vector<int> xs_, ys_, zs_;
};

} // namespace vtk

#endif // HARMONY_EXAMPLES_VTK_WRITER_HPP
