export interface AudioDevice {
  id: number;
  name: string;
  host: string;
  maxInputChannels: number;
}

export interface AudioDevices {
  input: AudioDevice[];
  output: AudioDevice[];
}
