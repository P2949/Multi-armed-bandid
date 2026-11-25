{
  description = "CS4106 Multi-Armed Bandit project";

  inputs.nixpkgs.url =
    "github:NixOS/nixpkgs/1f607aa79b6356ed45d3cd3c8079c196e79efa2c";

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};

      python = pkgs.python3.withPackages (ps: with ps; [
        numpy
        pandas
        tqdm
        seaborn
        matplotlib
        tkinter

        # Future experiments and testing
        scipy
        pytest
      ]);
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        packages = [
          python
          pkgs.ruff
        ];
      };
    };
}