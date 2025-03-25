
int main() {
    int in_channels = 8;
    int out_channels = 16;
    CliffordLinearImpl model(in_channels, out_channels, {-1}, true);

    torch::Tensor input = torch::randn({4, in_channels, 2});
    auto output = model._forward(input);
    std::cout << output.sizes() << std::endl;
    std::cout << std::endl;
    return 0;
}